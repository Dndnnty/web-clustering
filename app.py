"""
Main entry point for the Flask application
Sistem Pengelompokan Produk Pestisida
"""

from app import create_app

app = create_app()

if __name__ == '__main__':
    app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)
