from langchain_postgres import PGEngine

from settings import Settings


ENGINE = PGEngine.from_connection_string(url=Settings.DB_CONNECTION_URL)