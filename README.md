# RiceScan

RiceScan is a local web application for rice-field image analysis and yield
prediction. It uses FastAPI for the web server, SQLite for local data, OpenCV
for image processing, and scikit-learn for yield prediction.

## Install on another computer

See **[LOCAL_SETUP.md](LOCAL_SETUP.md)** for the complete Windows, macOS, and
Linux installation guide. It covers:

- required software and Python libraries;
- cloning or copying the project;
- creating an isolated Python environment;
- starting and testing the application;
- creating the first administrator account;
- transferring existing data and troubleshooting common errors.

## Quick start (Windows PowerShell)

Install Python 3.11 and Git first, then run:

```powershell
git clone https://github.com/Ziyon0615/RFP.git
Set-Location RFP
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

Open <http://127.0.0.1:8000/ui/login> in a browser. Keep the terminal open
while using the system and press `Ctrl+C` to stop it.

## Important files

- `main.py` - FastAPI server and application logic
- `requirements.txt` - complete pinned Python dependency list
- `loginpage.html` and `index.html` - application pages
- `templates/` and `static/` - server-rendered pages and styles
- `yield_data.db` - generated SQLite database (local data; not committed)
- `yield_model.pkl` - generated/trained model (not committed)
- `smoke_test.ps1` - optional Windows health and UI test

The application creates `yield_data.db` automatically on first launch. Always
run it from the project root because its file paths are relative to that folder.
