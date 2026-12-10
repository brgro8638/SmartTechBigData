using System.Globalization;
using Avalonia.Controls;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using Avalonia.Threading;
using Mat = OpenCvSharp.Mat;   // alias only: OpenCvSharp also has a "Window" class that would clash

namespace RoiApp;

public partial class MainWindow : Window
{
    private static readonly string[] TabNames =
        { "Original", "Segmentation", "Morphology", "ROIs", "Features", "Matching" };

    private static readonly FilePickerFileType ImageFilter = new("Images")
    {
        Patterns = new[] { "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff",
                           "*.PNG", "*.JPG", "*.JPEG", "*.BMP", "*.TIF", "*.TIFF" },
    };

    // Re-run the pipeline shortly after the last control change (debounce)
    private readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromMilliseconds(60) };
    private readonly Image[] _views;

    private Mat? _img;     // scene image
    private Mat? _query;   // image to look for in the scene
    private readonly Mat?[] _results = new Mat?[6];

    public MainWindow()
    {
        InitializeComponent();

        _views = new[] { ViewOriginal, ViewSeg, ViewMorph, ViewRois, ViewFeat, ViewMatch };

        SegCombo.ItemsSource = Pipeline.SegmentationMethods;
        SegCombo.SelectedIndex = 0;
        MorphCombo.ItemsSource = Pipeline.MorphOps;
        MorphCombo.SelectedItem = "Opening";
        ShapeCombo.ItemsSource = Pipeline.KernelShapes;
        ShapeCombo.SelectedItem = "Ellipse";
        DetectorCombo.ItemsSource = Pipeline.Detectors;
        DetectorCombo.SelectedIndex = 0;

        UpdateLabels();
        ThrSlider.IsEnabled = false;

        // Every control triggers a (debounced) re-run
        foreach (var slider in new[] { BlurSlider, ThrSlider, KSizeSlider, IterSlider,
                                       MinAreaSlider, MaxFeatSlider, RatioSlider })
            slider.ValueChanged += (_, _) => { UpdateLabels(); Schedule(); };

        foreach (var combo in new[] { SegCombo, MorphCombo, ShapeCombo, DetectorCombo })
            combo.SelectionChanged += (_, _) =>
            {
                ThrSlider.IsEnabled = Sel(SegCombo) == "Manual threshold";
                Schedule();
            };

        InvertCheck.IsCheckedChanged += (_, _) => Schedule();
        RestrictCheck.IsCheckedChanged += (_, _) => Schedule();

        _timer.Tick += (_, _) => { _timer.Stop(); Process(); };

        OpenButton.Click += async (_, _) => await OpenImageAsync(isQuery: false);
        QueryButton.Click += async (_, _) => await OpenImageAsync(isQuery: true);
        SaveButton.Click += async (_, _) => await SaveViewAsync();
    }

    private static string Sel(ComboBox combo) => (string)combo.SelectedItem!;

    private void Schedule()
    {
        _timer.Stop();
        _timer.Start();
    }

    private void UpdateLabels()
    {
        BlurLabel.Text = (2 * (int)BlurSlider.Value + 1).ToString();
        ThrLabel.Text = ((int)ThrSlider.Value).ToString();
        KSizeLabel.Text = (2 * (int)KSizeSlider.Value + 1).ToString();
        IterLabel.Text = ((int)IterSlider.Value).ToString();
        MinAreaLabel.Text = $"{(int)MinAreaSlider.Value * 10} px";
        MaxFeatLabel.Text = ((int)MaxFeatSlider.Value).ToString();
        RatioLabel.Text = (RatioSlider.Value / 100).ToString("0.00", CultureInfo.InvariantCulture);
    }

    // ------------------------------------------------------------ file actions

    private async Task OpenImageAsync(bool isQuery)
    {
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = isQuery ? "Open query image" : "Open image",
            AllowMultiple = false,
            FileTypeFilter = new[] { ImageFilter },
        });
        if (files.Count == 0) return;

        string? path = files[0].TryGetLocalPath();
        if (path == null) return;

        try
        {
            var loaded = Pipeline.LoadImage(path, isQuery ? 400 : 800);
            if (isQuery)
            {
                _query?.Dispose();
                _query = loaded;
                Tabs.SelectedIndex = 5;
            }
            else
            {
                _img?.Dispose();
                _img = loaded;
            }
            Process();
        }
        catch (Exception ex)
        {
            StatusText.Text = "Error: " + ex.Message;
        }
    }

    private async Task SaveViewAsync()
    {
        int i = Tabs.SelectedIndex;
        var mat = _results[i];
        if (mat == null) return;

        var file = await StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
        {
            Title = "Save view",
            SuggestedFileName = TabNames[i].ToLowerInvariant() + ".png",
            DefaultExtension = "png",
            FileTypeChoices = new[]
            {
                new FilePickerFileType("PNG") { Patterns = new[] { "*.png" } },
                new FilePickerFileType("JPEG") { Patterns = new[] { "*.jpg" } },
            },
        });
        string? path = file?.TryGetLocalPath();
        if (path == null) return;

        try
        {
            Pipeline.SaveImage(path, mat);
            StatusText.Text = "Saved " + path;
        }
        catch (Exception ex)
        {
            StatusText.Text = "Error: " + ex.Message;
        }
    }

    // ---------------------------------------------------------------- pipeline

    private void Process()
    {
        if (_img == null) return;

        try
        {
            var img = _img;

            using var grayBlur = Pipeline.Preprocess(img, 2 * (int)BlurSlider.Value + 1);
            var seg = Pipeline.Segment(grayBlur, Sel(SegCombo), (int)ThrSlider.Value,
                                       InvertCheck.IsChecked == true);
            var morph = Pipeline.Morphology(seg, Sel(MorphCombo), Sel(ShapeCombo),
                                            2 * (int)KSizeSlider.Value + 1, (int)IterSlider.Value);
            using var rois = Pipeline.FindRois(morph, (int)MinAreaSlider.Value * 10);
            var roiVis = Pipeline.DrawRois(img, rois.Contours, rois.Boxes);

            string detector = Sel(DetectorCombo);
            int n = (int)MaxFeatSlider.Value;
            Mat? mask = RestrictCheck.IsChecked == true ? rois.Mask : null;

            using var grayRaw = Pipeline.Preprocess(img);
            var (kps, desc) = Pipeline.Detect(grayRaw, detector, n, mask);
            desc?.Dispose();
            var featVis = Pipeline.DrawKeypoints(img, kps);

            string status = $"{rois.Boxes.Count} ROIs | {kps.Length} {detector} keypoints";
            Mat? matchVis = null;
            if (_query != null)
            {
                var res = Pipeline.MatchQuery(_query, img, detector, n, RatioSlider.Value / 100, mask);
                matchVis = Pipeline.DrawMatchResult(_query, img, res);
                status += $" | {res.Good.Count} good matches, {res.InlierCount} inliers → " +
                          (res.Found ? "query FOUND" : "query not found");
            }

            // Replace the previous results (index 0 is the scene itself, owned by _img)
            for (int i = 1; i < _results.Length; i++)
                _results[i]?.Dispose();
            _results[0] = img;
            _results[1] = seg;
            _results[2] = morph;
            _results[3] = roiVis;
            _results[4] = featVis;
            _results[5] = matchVis;

            for (int i = 0; i < _views.Length; i++)
                SetImage(_views[i], _results[i]);
            MatchHint.IsVisible = matchVis == null;

            StatusText.Text = status;
        }
        catch (Exception ex)
        {
            StatusText.Text = "Error: " + ex.Message;
        }
    }

    private static void SetImage(Image view, Mat? mat)
    {
        var old = view.Source as IDisposable;
        if (mat == null)
        {
            view.Source = null;
        }
        else
        {
            using var stream = new MemoryStream(Pipeline.ToBmpBytes(mat));
            view.Source = new Bitmap(stream);
        }
        old?.Dispose();
    }
}
