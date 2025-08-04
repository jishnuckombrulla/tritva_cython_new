import pymongo

class MonogModel:
    def __init__(self, client: object,workspace:str):

        self.client= client   
        #parameter vision is a database
        self.db =  client.get_database(workspace) #self.client.get_database(database)

    def get_databases(self):
        return list(self.client.list_database_names())
    
    def delete_database(self,workspace):
        self.client.drop_database(workspace)
        
    def get_collections(self):
        return self.db.list_collection_names()

    
    def create_collection(self, collection_name: str):
        if collection_name not in self.db.list_collection_names():
            self.db.create_collection(collection_name)

    def get_documents(self, collection_name: str, where: dict = None, sortby: str = None, orderby: str = None, limit: int = None):
        collection = self.db[collection_name]
        query = collection.find(where or {})
        
        if sortby:
            order = pymongo.DESCENDING if orderby == "DESC" else pymongo.ASCENDING
            query = query.sort(sortby, order)
        
        if limit:
            query = query.limit(limit)
        
        return list(query)
    
    def get_document(self,collection_name : str,where :dict=None):
        
        collection = self.db[collection_name]
       
        if where:
            return collection.find_one(where)
        return  collection.find_one()

    def get_unique_values(self,collection_name : str,key:str,where: dict=None):

        collection = self.db[collection_name]
        unique_values = collection.distinct(key)

        if where:
            unique_values = collection.distinct(key, where)

        return list(unique_values)
        
    def create_document(self, collection_name: str, document: list,id_field : str=None):
        
        
        collection = self.db[collection_name]
        if id_field:
            for doc in document:
                result = collection.insert_one(doc)
                inserted_id = str(result.inserted_id) 
                collection.update_one({"_id": result.inserted_id}, {"$set": {id_field: inserted_id}})

        else:
            collection.insert_many(document)

       

    def update_document(self, collection_name: str, value: list,where :dict):
       
        collection = self.db[collection_name]
        update = {"$set": value} 
        collection.update_many(where, update)


    def delete_document(self, collection_name: str, document: dict):
       
        collection = self.db[collection_name]
        collection.delete_one(document) 

    def delete_all_documents(self, collection_name: str):
        collection = self.db[collection_name]
        result = collection.delete_many({})
        return result.deleted_count


