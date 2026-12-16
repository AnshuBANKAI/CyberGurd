"""Entry point.   dev:  python app.py      prod:  gunicorn -w 2 -b 0.0.0.0:8000 app:app"""
from cyberguard.config import Config
from cyberguard.web import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=Config().debug)   # debug OFF unless FLASK_DEBUG=1
