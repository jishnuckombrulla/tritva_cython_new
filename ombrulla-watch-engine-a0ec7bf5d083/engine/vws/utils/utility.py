import os

def precheck_config():        

    required_env_variables = [ 'MONGO_DB_CONNECTION','MG_DB_NAME','TRITVA_STORAGE_PATH']
    for env_var in required_env_variables:
        if not os.getenv(env_var):
            raise Exception(f"Environment variable {env_var} is not set.")
