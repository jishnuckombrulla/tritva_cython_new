import json
import paho.mqtt.client as mqtt
from multiprocessing import Queue,shared_memory
from engine.logger import WatchLogger

class MqttConnection:

    def __init__(self, broker_address, broker_port):
        self.broker_address = broker_address
        self.broker_port = broker_port
        self.client = mqtt.Client()
        self.client.max_inflight_messages_set(100)
        # self.mqtt_queue = Queue()
        self.message_queue = None
        self.subscription_queue = None  # Queue for subscription requests
        self.logger = WatchLogger.get_logger()
        # self.client.on_message = self.on_message

    def connect(self):
        try:
            print("Connecting to MQTT broker...")
            self.client.connect(self.broker_address, self.broker_port)
            self.client.loop_start()
        except Exception as e:
            self.logger.error(f"Failed to connect MQTT {str(e)}")

    def publish_message(self, topic, message):
        try:
            message_dumb = json.dumps(message)
            if topic in ["watch/result", "watch/status"]:
                # self.write_dict_to_json(message_dumb, "message.json")
                pass
            self.client.publish(topic, message_dumb, 2)
        except Exception as e:
            self.logger.error(f"Error publishing message: {e}")
            

    def disconnect(self):
        self.client.loop_stop()
        self.client.disconnect()
    
    # Function to write the data as json:
    def write_dict_to_json(self, data, file_path):
        try:
            with open(file_path, 'w') as json_file:
                json.dump(data, json_file, indent=4)
            print(f"Dictionary successfully written to {file_path}")
        except Exception as e:
            print(f"An error occurred while writing to the file: {e}")