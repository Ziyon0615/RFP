# RiceScan local installation guide

This guide installs RiceScan on a Windows PC or another laptop. macOS/Linux
commands are included where they differ. No separate database server is needed:
the application uses Python's built-in SQLite support.

## 1. Software to install

Install these before copying or cloning the project:

1. **Python 3.11 (64-bit)** from <https://www.python.org/downloads/>. On
   Windows, select **Add Python to PATH** during installation. Python 3.11 is
   recommended because this project has been verified with Python 3.11.
2. **Git** from <https://git-scm.com/downloads> if the project will be cloned
   from GitHub. Git is not required when transferring the project as a ZIP.
3. A modern browser such as Chrome, Edge, or Firefox.
4. Optional: Visual Studio Code for editing the project.

You do **not** need to install SQLite, Node.js, XAMPP, MySQL, or PostgreSQL.

Verify the installation in a new PowerShell window:

```powershell
py --version
git --version
```

If `py` is unavailable but `python` works, use `python` in place of `py -3.11`
in the commands below.

## 2. Get the project

### Option A: clone from GitHub

```powershell
git clone https://github.com/Ziyon0615/RFP.git
Set-Location RFP
```

### Option B: transfer a ZIP

Extract the ZIP, open PowerShell in the extracted folder, and confirm that
`main.py`, `requirements.txt`, `static`, and `templates` are present:

```powershell
Get-ChildItem
```

Do not copy an existing `venv` or `.venv` directory from another computer.
Virtual environments contain machine-specific paths and must be recreated.

## 3. Create the Python environment

Run these commands from the folder containing `main.py`.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

`Set-ExecutionPolicy` applies only to the current PowerShell window. In Command
Prompt (`cmd.exe`), activate with `.venv\Scripts\activate.bat` instead.

### macOS or Linux

Install Python 3.11 with your operating system's package manager if necessary,
then run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

On Debian/Ubuntu, creating a virtual environment may first require:

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip libgl1 libglib2.0-0
```

## 4. Python libraries installed

`python -m pip install -r requirements.txt` installs every required direct and
supporting library at the tested versions. The main libraries are:

- FastAPI, Starlette, Uvicorn, AnyIO, h11, Click, and Colorama - API/web server
- NumPy, SciPy, pandas, scikit-learn, joblib, and threadpoolctl - data analysis
  and prediction model
- OpenCV and Pillow - uploaded image processing
- Pydantic and its typing packages - request/data validation
- Jinja2 and aiofiles - templates and static files
- python-multipart - uploaded files and form data
- schedule - daily background model retraining
- passlib/bcrypt - compatibility with older password hashes
- python-dateutil, pytz, and tzdata - date and timezone support

The authoritative, complete version-pinned list is `requirements.txt`. Do not
install each package manually; using that file produces a repeatable setup.

## 5. Start the system

With the virtual environment active and PowerShell still in the project root:

```powershell
python main.py
```

Or start the same application with Uvicorn's development auto-reload:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Wait until the terminal reports that Uvicorn is running, then open:

- Login: <http://127.0.0.1:8000/ui/login>
- Application: <http://127.0.0.1:8000/ui/app>
- Health check: <http://127.0.0.1:8000/health>
- Interactive API documentation: <http://127.0.0.1:8000/docs>

Keep the terminal open. Press `Ctrl+C` to stop the server, then run `deactivate`
to leave the virtual environment.

## 6. Create the first administrator

A new clone has no default admin password. This is intentional: credentials
must not be stored in Git. Create an account on the login page using the Sign Up
form. New accounts are initially pending. With the server stopped, promote that
account from the project root by replacing the email below:

```powershell
@'
import sqlite3

email = "YOUR_EMAIL@example.com"
with sqlite3.connect("yield_data.db") as connection:
    result = connection.execute(
        "UPDATE users SET role = 'admin', approval_status = 'approved', is_active = 1 WHERE email = ?",
        (email,),
    )
    if result.rowcount != 1:
        raise SystemExit("Account not found. Sign up first and check the email address.")
print("Administrator account enabled.")
'@ | python -
```

On macOS/Linux, save the same Python code temporarily or run it through a shell
here-document. Restart the server and sign in with the email/password entered on
the Sign Up form. The admin can approve later farmer registrations in the admin
dashboard.

## 7. Verify the installation

While the server is running, open another PowerShell window and request the
health endpoint:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

The response should contain `status` equal to `ok`. The `model_loaded` value may
be `false` on a fresh installation; the application then uses its fallback
yield calculation until enough training data exists. You can next create an
account, sign in, upload a JPG/PNG rice-field image, and confirm that an analysis
result appears. The repository also includes `smoke_test.ps1` for development,
but its account-flow assumptions may require an existing approved test user.

## 8. Move existing data to another computer

The following runtime files are intentionally excluded from Git:

- `yield_data.db` - users, analysis history, and application data
- `yield_model.pkl` - trained prediction model
- `historical_data.csv` - optional local dataset

For a clean installation, do not copy them; RiceScan creates a new database. To
migrate an existing installation, stop RiceScan on both computers and manually
copy the required files into the new project root. Keep a backup of the original
database. Never commit a real database because it can contain user information
and password hashes.

## 9. Use from another device on the same network

Normal local use requires no firewall changes. To expose the server to another
device on a trusted LAN, start it with:

```powershell
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Allow TCP port 8000 through the host computer's firewall only for the private
network, then browse to `http://HOST_COMPUTER_IP:8000/ui/login`. The current
front-end contains localhost API addresses, so full remote-device use also
requires changing those URLs to the host computer's IP or making them relative.
Do not expose this development server directly to the public internet.

## 10. Troubleshooting

### `py`, `python`, or `git` is not recognized

Close and reopen PowerShell after installation. Reinstall Python with **Add
Python to PATH** enabled, or use the Windows `py` launcher.

### PowerShell says script execution is disabled

Run this in the same terminal before activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### `ModuleNotFoundError`

Activate `.venv`, install the requirements again, and always invoke pip through
the active Python:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Port 8000 is already in use

Stop the other server with `Ctrl+C`. The included pages expect port 8000, so
using a different port also requires updating their localhost URLs.

### OpenCV cannot load a shared library on Linux

Install the OS packages shown in the Debian/Ubuntu command in section 3. These
are system libraries and therefore are not installed by pip.

### Start command cannot find templates, HTML, or the database

Run the command from the project root—the same directory as `main.py`. RiceScan
currently uses relative paths for these files.
