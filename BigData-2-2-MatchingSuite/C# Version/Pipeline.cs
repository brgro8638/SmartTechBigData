// Image-processing pipeline (OpenCV only, no GUI code).
//
// gray + blur -> segmentation -> morphology -> ROIs (contours)
//             -> feature detection (SIFT / ORB / Shi-Tomasi) -> matching
using OpenCvSharp;
using OpenCvSharp.Features2D;

namespace RoiApp;

public sealed class RoiResult : IDisposable
{
    public List<Point[]> Contours { get; }
    public List<Rect> Boxes { get; }
    public Mat Mask { get; }   // filled ROIs, 255 inside

    public RoiResult(List<Point[]> contours, List<Rect> boxes, Mat mask)
    {
        Contours = contours;
        Boxes = boxes;
        Mask = mask;
    }

    public void Dispose() => Mask.Dispose();
}

public sealed class MatchResult
{
    public KeyPoint[] KpQuery { get; init; } = Array.Empty<KeyPoint>();
    public KeyPoint[] KpScene { get; init; } = Array.Empty<KeyPoint>();
    public List<DMatch> Good { get; init; } = new();   // matches that passed the ratio test
    public Point[]? Quad { get; init; }                // query outline in the scene (null = not found)
    public bool[]? Inliers { get; init; }              // RANSAC inlier flag per entry of Good

    public bool Found => Quad != null;
    public int InlierCount => Inliers?.Count(b => b) ?? 0;
}

public static class Pipeline
{
    public static readonly string[] SegmentationMethods = { "Otsu", "Manual threshold", "Adaptive (Gaussian)" };
    public static readonly string[] MorphOps = { "None", "Erosion", "Dilation", "Opening", "Closing" };
    public static readonly string[] KernelShapes = { "Rectangle", "Ellipse", "Cross" };
    public static readonly string[] Detectors = { "SIFT", "ORB", "Shi-Tomasi" };

    // ------------------------------------------------------------------
    // I/O helpers
    // ------------------------------------------------------------------

    /// <summary>Read an image (works with non-ASCII paths) and shrink it for speed.</summary>
    public static Mat LoadImage(string path, int maxSide = 800)
    {
        var img = Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
        if (img.Empty())
        {
            img.Dispose();
            throw new InvalidDataException($"Could not read image: {path}");
        }

        double scale = (double)maxSide / Math.Max(img.Width, img.Height);
        if (scale < 1)
        {
            var small = new Mat();
            Cv2.Resize(img, small, new Size(0, 0), scale, scale, InterpolationFlags.Area);
            img.Dispose();
            return small;
        }
        return img;
    }

    public static void SaveImage(string path, Mat img)
    {
        string ext = Path.GetExtension(path);
        if (string.IsNullOrEmpty(ext))
        {
            ext = ".png";
            path += ext;
        }
        Cv2.ImEncode(ext, img, out byte[] buf);
        File.WriteAllBytes(path, buf);
    }

    /// <summary>Encode as BMP (fast) so the GUI can turn it into a bitmap.</summary>
    public static byte[] ToBmpBytes(Mat m)
    {
        if (m.Channels() == 1)
        {
            using var bgr = new Mat();
            Cv2.CvtColor(m, bgr, ColorConversionCodes.GRAY2BGR);
            Cv2.ImEncode(".bmp", bgr, out byte[] gray);
            return gray;
        }
        Cv2.ImEncode(".bmp", m, out byte[] color);
        return color;
    }
    
    // Preprocessing, segmentation, morphology
    public static Mat Preprocess(Mat img, int blurK = 1)
    {
        var gray = new Mat();
        Cv2.CvtColor(img, gray, ColorConversionCodes.BGR2GRAY);
        if (blurK > 1)
            Cv2.GaussianBlur(gray, gray, new Size(blurK, blurK), 0);
        return gray;
    }

    /// <summary>Returns a binary mask (255 = foreground).</summary>
    public static Mat Segment(Mat gray, string method, int thresh = 127, bool invert = false)
    {
        var mode = invert ? ThresholdTypes.BinaryInv : ThresholdTypes.Binary;
        var mask = new Mat();
        switch (method)
        {
            case "Otsu":
                Cv2.Threshold(gray, mask, 0, 255, mode | ThresholdTypes.Otsu);
                break;
            case "Manual threshold":
                Cv2.Threshold(gray, mask, thresh, 255, mode);
                break;
            case "Adaptive (Gaussian)":
                Cv2.AdaptiveThreshold(gray, mask, 255, AdaptiveThresholdTypes.GaussianC, mode, 35, 5);
                break;
            default:
                mask.Dispose();
                throw new ArgumentException($"Unknown segmentation method: {method}");
        }
        return mask;
    }

    public static Mat Morphology(Mat mask, string op, string shape, int ksize, int iterations)
    {
        if (op == "None")
            return mask.Clone();

        var kernelShape = shape switch
        {
            "Ellipse" => MorphShapes.Ellipse,
            "Cross" => MorphShapes.Cross,
            _ => MorphShapes.Rect,
        };
        var morphType = op switch
        {
            "Erosion" => MorphTypes.Erode,
            "Dilation" => MorphTypes.Dilate,
            "Opening" => MorphTypes.Open,    // erosion followed by dilation
            "Closing" => MorphTypes.Close,   // dilation followed by erosion
            _ => throw new ArgumentException($"Unknown morphology operation: {op}"),
        };

        using var kernel = Cv2.GetStructuringElement(kernelShape, new Size(ksize, ksize));
        var result = new Mat();
        Cv2.MorphologyEx(mask, result, morphType, kernel, iterations: iterations);
        return result;
    }

    // Regions of interest
    /// <summary>Contours of the white blobs larger than minArea, their boxes and a filled mask.</summary>
    public static RoiResult FindRois(Mat mask, int minArea)
    {
        var all = Cv2.FindContoursAsArray(mask, RetrievalModes.External, ContourApproximationModes.ApproxSimple);
        var contours = all.Where(c => Cv2.ContourArea(c) >= minArea).ToList();
        var boxes = contours.Select(c => Cv2.BoundingRect(c)).ToList();

        var roiMask = new Mat(mask.Size(), MatType.CV_8UC1, Scalar.All(0));
        if (contours.Count > 0)
            Cv2.DrawContours(roiMask, contours, -1, Scalar.All(255), -1);
        return new RoiResult(contours, boxes, roiMask);
    }

    public static Mat DrawRois(Mat img, List<Point[]> contours, List<Rect> boxes)
    {
        var output = img.Clone();
        if (contours.Count > 0)
            Cv2.DrawContours(output, contours, -1, new Scalar(0, 255, 0), 1);
        for (int i = 0; i < boxes.Count; i++)
        {
            var r = boxes[i];
            Cv2.Rectangle(output, r, new Scalar(0, 0, 255), 2);
            Cv2.PutText(output, (i + 1).ToString(), new Point(r.X + 3, r.Y + 18),
                        HersheyFonts.HersheySimplex, 0.6, new Scalar(0, 0, 255), 2, LineTypes.AntiAlias);
        }
        return output;
    }

    // Feature detection
    /// <summary>Returns keypoints and descriptors (descriptors are null if nothing was found).</summary>
    public static (KeyPoint[] Keypoints, Mat? Descriptors) Detect(
        Mat gray, string detector, int maxFeatures, Mat? mask = null)
    {
        if (mask != null && Cv2.CountNonZero(mask) == 0)
            return (Array.Empty<KeyPoint>(), null);

        using var noMask = new Mat();          // an empty mask means "whole image"
        Mat maskArg = mask ?? noMask;
        var desc = new Mat();
        KeyPoint[] kps;

        switch (detector)
        {
            case "SIFT":
                using (var sift = SIFT.Create(maxFeatures))
                    sift.DetectAndCompute(gray, maskArg, out kps, desc);
                break;

            case "ORB":
                using (var orb = ORB.Create(maxFeatures))
                    orb.DetectAndCompute(gray, maskArg, out kps, desc);
                break;

            case "Shi-Tomasi":
                // Shi-Tomasi only finds corners (no descriptors), so we describe them with ORB.
                Point2f[] pts = Cv2.GoodFeaturesToTrack(gray, maxFeatures, 0.01, 7, maskArg, 3, false, 0.04);
                kps = pts.Select(p => new KeyPoint(p.X, p.Y, 15f, 0f)).ToArray();
                if (kps.Length > 0)
                {
                    using var describer = ORB.Create();
                    describer.Compute(gray, ref kps, desc);
                }
                break;

            default:
                desc.Dispose();
                throw new ArgumentException($"Unknown detector: {detector}");
        }

        if (desc.Empty())
        {
            desc.Dispose();
            return (kps, null);
        }
        return (kps, desc);
    }

    public static Mat DrawKeypoints(Mat img, KeyPoint[] kps)
    {
        var output = new Mat();
        Cv2.DrawKeypoints(img, kps, output, new Scalar(0, 255, 0), DrawMatchesFlags.DrawRichKeypoints);
        return output;
    }

    // Matching
    public static MatchResult MatchQuery(Mat query, Mat scene, string detector, int maxFeatures,
                                         double ratio, Mat? sceneMask = null)
    {
        using var queryGray = Preprocess(query);
        using var sceneGray = Preprocess(scene);
        var (kq, dq) = Detect(queryGray, detector, maxFeatures);
        var (ks, ds) = Detect(sceneGray, detector, maxFeatures, sceneMask);

        var good = new List<DMatch>();
        if (dq != null && ds != null && dq.Rows >= 2 && ds.Rows >= 2)
        {
            using var matcher = new BFMatcher(detector == "SIFT" ? NormTypes.L2 : NormTypes.Hamming);
            DMatch[][] pairs = matcher.KnnMatch(dq, ds, 2);
            // Lowe's ratio test: keep a match only if it is clearly better than the 2nd best
            foreach (var p in pairs)
                if (p.Length == 2 && p[0].Distance < ratio * p[1].Distance)
                    good.Add(p[0]);
        }
        dq?.Dispose();
        ds?.Dispose();

        Point[]? quad = null;
        bool[]? inliers = null;
        if (good.Count >= 4)
        {
            var src = good.Select(m => new Point2d(kq[m.QueryIdx].Pt.X, kq[m.QueryIdx].Pt.Y)).ToArray();
            var dst = good.Select(m => new Point2d(ks[m.TrainIdx].Pt.X, ks[m.TrainIdx].Pt.Y)).ToArray();

            using var inlierMask = new Mat();
            using var homography = Cv2.FindHomography(src, dst, HomographyMethods.Ransac, 5.0, inlierMask);
            if (!homography.Empty())
            {
                var corners = new[]
                {
                    new Point2d(0, 0), new Point2d(query.Width, 0),
                    new Point2d(query.Width, query.Height), new Point2d(0, query.Height),
                };
                Point2d[] projected = Cv2.PerspectiveTransform(corners, homography);
                var candidate = projected
                    .Select(p => new Point((int)Math.Round(p.X), (int)Math.Round(p.Y)))
                    .ToArray();

                if (Cv2.IsContourConvex(candidate))   // otherwise the homography is degenerate
                {
                    quad = candidate;
                    inliers = new bool[good.Count];
                    for (int i = 0; i < good.Count; i++)
                        inliers[i] = inlierMask.Get<byte>(i, 0) != 0;
                }
            }
        }

        return new MatchResult { KpQuery = kq, KpScene = ks, Good = good, Quad = quad, Inliers = inliers };
    }

    public static Mat DrawMatchResult(Mat query, Mat scene, MatchResult res)
    {
        using var sceneVis = scene.Clone();
        IEnumerable<DMatch> toDraw = res.Good;
        if (res.Quad != null && res.Inliers != null)
        {
            Cv2.Polylines(sceneVis, new[] { res.Quad }, true, new Scalar(0, 255, 0), 3, LineTypes.AntiAlias);
            toDraw = res.Good.Where((m, i) => res.Inliers[i]);
        }

        var output = new Mat();
        Cv2.DrawMatches(query, res.KpQuery, sceneVis, res.KpScene, toDraw, output,
                        matchColor: new Scalar(0, 255, 255),
                        flags: DrawMatchesFlags.NotDrawSinglePoints);
        return output;
    }
}
