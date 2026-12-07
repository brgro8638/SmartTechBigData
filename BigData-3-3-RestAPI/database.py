import mysql.connector

class Database:
    def __enter__(self):
        self.conn = mysql.connector.connect(
            host="tarjeim.mysql.pythonanywhere-services.com",
            user="tarjeim",
            password="dette er selvsagt hemmelig",
            database="tarjeim$symptom_tracker"
        )
        self.cursor = self.conn.cursor(dictionary=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.conn.commit()
        else:
            self.conn.rollback()
        self.cursor.close()
        self.conn.close()
        return False

    # ---------- helpers ----------

    def _one(self, sql, params=()):
        self.cursor.execute(sql, params)
        return self.cursor.fetchone()

    def _all(self, sql, params=()):
        self.cursor.execute(sql, params)
        return self.cursor.fetchall()

    def _exec(self, sql, params=()):
        self.cursor.execute(sql, params)
        return self.cursor.lastrowid

    # ---------- auth / users ----------

    def email_exists(self, email):
        return self._one("SELECT 1 AS x FROM users WHERE email = %s", (email,)) is not None

    def username_exists(self, username):
        return self._one("SELECT 1 AS x FROM users WHERE username = %s", (username,)) is not None

    def register_user(self, email, username, pw_hash, country=None):
        return self._exec(
            "INSERT INTO users (email, username, password_hash, country) VALUES (%s, %s, %s, %s)",
            (email, username, pw_hash, country),
        )

    def get_user_hashed(self, email):
        row = self._one(
            "SELECT id, password_hash, role FROM users WHERE email = %s", (email,)
        )
        if row is None:
            return None
        return row["id"], row["password_hash"], row["role"]

    def get_user(self, user_id):
        return self._one(
            "SELECT id, email, username, role, country, created_at FROM users WHERE id = %s",
            (user_id,),
        )

    def get_users(self, role=None, country=None):
        sql = "SELECT id, email, username, role, country, created_at FROM users WHERE 1=1"
        params = []
        if role:
            sql += " AND role = %s"
            params.append(role)
        if country:
            sql += " AND country = %s"
            params.append(country)
        sql += " ORDER BY id"
        return self._all(sql, params)

    def update_user(self, user_id, username=None, email=None, country=None, role=None):
        fields, params = [], []
        if username is not None:
            fields.append("username = %s")
            params.append(username)
        if email is not None:
            fields.append("email = %s")
            params.append(email)
        if country is not None:
            fields.append("country = %s")
            params.append(country)
        if role is not None:
            fields.append("role = %s")
            params.append(role)
        if not fields:
            return
        params.append(user_id)
        self._exec(f"UPDATE users SET {', '.join(fields)} WHERE id = %s", params)

    def delete_user(self, user_id):
        self._exec("DELETE FROM users WHERE id = %s", (user_id,))

    # ---------- symptoms ----------

    def get_symptoms(self):
        return self._all("SELECT id, name FROM symptoms ORDER BY name")

    def get_symptom_ids(self, names):
        """Returns {name: id} for the names that exist."""
        if not names:
            return {}
        placeholders = ", ".join(["%s"] * len(names))
        rows = self._all(
            f"SELECT id, name FROM symptoms WHERE name IN ({placeholders})", list(names)
        )
        return {r["name"]: r["id"] for r in rows}

    # ---------- reports ----------

    def get_reports(self, user_id=None, report_id=None):
        sql = (
            "SELECT r.id, r.user_id, r.notes, r.created_at, "
            "GROUP_CONCAT(s.name ORDER BY s.name SEPARATOR '|') AS symptoms "
            "FROM reports r "
            "LEFT JOIN report_symptoms rs ON rs.report_id = r.id "
            "LEFT JOIN symptoms s ON s.id = rs.symptom_id "
            "WHERE 1=1"
        )
        params = []
        if user_id is not None:
            sql += " AND r.user_id = %s"
            params.append(user_id)
        if report_id is not None:
            sql += " AND r.id = %s"
            params.append(report_id)
        sql += " GROUP BY r.id ORDER BY r.created_at DESC"
        rows = self._all(sql, params)
        for r in rows:
            r["symptoms"] = r["symptoms"].split("|") if r["symptoms"] else []
        return rows

    def get_report(self, report_id):
        rows = self.get_reports(report_id=report_id)
        return rows[0] if rows else None

    def _set_report_symptoms(self, report_id, symptom_ids):
        self._exec("DELETE FROM report_symptoms WHERE report_id = %s", (report_id,))
        for sid in symptom_ids:
            self._exec(
                "INSERT INTO report_symptoms (report_id, symptom_id) VALUES (%s, %s)",
                (report_id, sid),
            )

    def create_report(self, user_id, notes, symptom_ids):
        report_id = self._exec(
            "INSERT INTO reports (user_id, notes) VALUES (%s, %s)", (user_id, notes)
        )
        self._set_report_symptoms(report_id, symptom_ids)
        return report_id

    def update_report(self, report_id, notes, symptom_ids):
        self._exec("UPDATE reports SET notes = %s WHERE id = %s", (notes, report_id))
        self._set_report_symptoms(report_id, symptom_ids)

    def delete_report(self, report_id):
        self._exec("DELETE FROM reports WHERE id = %s", (report_id,))

    # ---------- tracking ----------

    def log_request(self, user_id, method, endpoint, path, status_code, duration_ms):
        self._exec(
            "INSERT INTO request_log (user_id, method, endpoint, path, status_code, duration_ms) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (user_id, method, endpoint, path, status_code, duration_ms),
        )

    def get_recent_activity(self, limit=50):
        return self._all(
            "SELECT id, user_id, method, endpoint, path, status_code, duration_ms, created_at "
            "FROM request_log ORDER BY id DESC LIMIT %s",
            (limit,),
        )

    def get_usage_stats(self):
        totals = self._one(
            "SELECT COUNT(*) AS total_requests, AVG(duration_ms) AS avg_duration_ms "
            "FROM request_log"
        )
        per_endpoint = self._all(
            "SELECT method, endpoint, COUNT(*) AS requests, AVG(duration_ms) AS avg_duration_ms "
            "FROM request_log GROUP BY method, endpoint ORDER BY requests DESC"
        )
        per_user = self._all(
            "SELECT user_id, COUNT(*) AS requests FROM request_log "
            "WHERE user_id IS NOT NULL GROUP BY user_id ORDER BY requests DESC LIMIT 20"
        )
        # AVG() returns Decimal, convert so jsonify is happy
        totals["avg_duration_ms"] = float(totals["avg_duration_ms"] or 0)
        for row in per_endpoint:
            row["avg_duration_ms"] = float(row["avg_duration_ms"] or 0)
        return {"totals": totals, "per_endpoint": per_endpoint, "per_user": per_user}

    # ---------- segmentation ----------

    def get_segments(self, by):
        # Whitelist, never put user input straight into SQL
        column = {"role": "role", "country": "country"}[by]
        return self._all(
            f"SELECT COALESCE({column}, 'unknown') AS segment, COUNT(*) AS users "
            f"FROM users GROUP BY segment ORDER BY users DESC"
        )

    # ---------- pattern recognition ----------

    def get_symptom_patterns(self, min_size=2, limit=10):
        """Most common exact symptom combinations across all reports."""
        return self._all(
            "SELECT combo, COUNT(*) AS occurrences FROM ("
            "  SELECT rs.report_id, "
            "         GROUP_CONCAT(s.name ORDER BY s.name SEPARATOR ', ') AS combo "
            "  FROM report_symptoms rs JOIN symptoms s ON s.id = rs.symptom_id "
            "  GROUP BY rs.report_id HAVING COUNT(*) >= %s"
            ") t GROUP BY combo ORDER BY occurrences DESC LIMIT %s",
            (min_size, limit),
        )
