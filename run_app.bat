@echo off
echo Starting Bridge Condition AI App...
echo Open your browser to http://localhost:8000 after the server starts.
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
pause
