# Symptom Tracker

A small RESTful API (Flask + MySQL) for logging symptoms and spotting common symptom combinations, with a single-page web client (`index.html`) that talks to it. The API is hypermedia-driven (HATEOAS): clients start at `/api/` and discover everything else through links.

Note that this solution makes several compromises in relation to the original assignment, and is in essence a smaller, less complex version of what the assignment asked for. However, it has many of the key features and could provide a decent scaffold for the "real" thing. 

## Features

- **Accounts and auth**: register and log in with email and password. Passwords are hashed with bcrypt, and login returns a JWT (valid for 1 hour) that carries the user's role.
- **Roles**: `user` and `admin`. Users manage their own data; admins can see and manage everything.
- **Symptom reports**: create, read, update and delete reports made of one or more predefined symptoms plus optional notes. Users see only their own reports; admins see all.
- **Pattern insights**: shows the most common exact symptom combinations across all reports, with a configurable minimum combination size.
- **Admin tools**:
  - Usage statistics (total requests, average response time, per endpoint, per user)
  - Recent activity log (every request is logged with user, method, path, status and duration)
  - User segmentation by role or country
  - User listing with filters, role changes and user deletion

## Endpoints

| Method | Path | Access | Description |
|---|---|---|---|
| GET | `/api/` | Public | Entry point, returns links to all resources |
| POST | `/api/auth/register` | Public | Create an account |
| POST | `/api/auth/login` | Public | Get a JWT |
| GET | `/api/symptoms` | Public | List available symptoms |
| GET | `/api/users/me` | User | Current user's profile |
| GET | `/api/users` | Admin | List users (`?role=`, `?country=`) |
| GET / PUT / DELETE | `/api/users/<id>` | Owner or admin | Read, update or delete a user (only admins can change `role`) |
| GET / POST | `/api/reports` | User | List own reports (all for admins) / create a report |
| GET / PUT / DELETE | `/api/reports/<id>` | Owner or admin | Read, update or delete a report |
| GET | `/api/insights/patterns` | User | Common symptom combinations (`?min_size=`, `?limit=`) |
| GET | `/api/segments` | Admin | User counts grouped by `?by=role` or `?by=country` |
| GET | `/api/stats/usage` | Admin | Request statistics |
| GET | `/api/activity` | Admin | Recent request log (`?limit=`) |

Authenticated requests send the header `Authorization: Bearer <token>`.

## What is HATEOAS?

HATEOAS (Hypermedia As The Engine Of Application State) is a REST constraint where the server's responses tell the client what it can do next. Instead of hard-coding URLs and rules, the client gets links in each response and follows them, much like a person browsing a website by clicking links rather than typing addresses.

In this API every response includes a `_links` object:

```json
{
  "id": 7,
  "notes": "Worse in the evening",
  "symptoms": ["Cough", "Fever"],
  "_links": {
    "self":       { "href": "/api/reports/7", "method": "GET" },
    "collection": { "href": "/api/reports",   "method": "GET" },
    "update":     { "href": "/api/reports/7", "method": "PUT" },
    "delete":     { "href": "/api/reports/7", "method": "DELETE" }
  }
}
```
The main benefits of HATEOAS are that clients don't need to know anything but the entry point, which 
allows the developers to change URLs without breaking the clients. The links also tell the client
which HTTP methods to use for each request. It is essentially a state machine, serving the client options
based on their state.

## Running

If you want to skip this step, the provided source files are already running on:
https://tarjeim.pythonanywhere.com/
Log in with "admin@test.no" "adminpass" to view admin features, or create a new account to try the user experience.

1. Create the MySQL database (mysql prompt): `CREATE DATABASE symptom_tracker;`, and create tables from schema: `USE symptom_tracker; SOURCE /path/to/schema.sql;`
2. Install dependencies: `flask`, `flask-jwt-extended`, `flask-bcrypt`, `mysql-connector-python`.
3. Set your database credentials in `database.py` and a strong `JWT_SECRET_KEY` in `flask_app.py`.
4. Run `python flask_app.py` or deploy to a WSGI host such as PythonAnywhere. The API serves `index.html` from the `static` folder at `/`.
5. If the page is hosted separately from the API, set the API URL under "Server settings" in the web client and enable CORS on the server.

## Project structure

- `flask_app.py`: routes, auth, HATEOAS link generation, request logging
- `database.py`: all SQL, wrapped in a `Database` context manager
- `schema.sql`: SQL table setup for the database.
- `index.html`: single-page client
