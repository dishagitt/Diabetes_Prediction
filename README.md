# Diabetes Prediction ML Project

This is a Machine Learning diabetes prediction Model using FastAPI and scikit-learn.

## Setup

1. Create and activate the virtual environment:
   - Windows:
     ```powershell
     py -3.12 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```

2. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Run the FastAPI app:
   ```powershell
   uvicorn main:app --reload
   ```

## Project Structure

- `.venv/` - local Python 3.12 virtual environment
- `requirements.txt` - pinned Python dependencies
- `README.md` - project overview and setup instructions
- `.gitignore` - files to ignore in git

## Next Steps

- Add your FastAPI application in `main.py`
- Train a diabetes prediction model using scikit-learn
- Add endpoints to serve predictions and model metadata

## Notes

- This project is configured for Python 3.12.
- Keep the virtual environment out of source control by using `.gitignore`.
