from flask import current_app, Flask
import os
from pymongo import MongoClient
from vws.mongo import MonogModel

class MongoExtension:
    def __init__(self, app: Flask =None): 
        if app is not None:
            self.init_app(app)

    def init_app(self, app: Flask):
        app.extensions["mongodb"] = MongoClient(app.config['MONGODB_URI'])
        app.extensions["mongo_model"] =MonogModel(MongoClient(app.config['MONGODB_URI']),os.getenv('MG_DB_NAME')) 
        app.teardown_appcontext(self.teardown)

    def get_db(self, workspace: str):
        if not hasattr(current_app.extensions, 'mongodb'):
            self.init_app(current_app)
        return current_app.extensions["mongodb"].get_database(workspace)

    def teardown(self, exception):
        self.close_db()

    def close_db(self):
        if hasattr(current_app.extensions, 'mongodb'):
            current_app.extensions["mongodb"].close()
            del current_app.extensions.mongodb

            
