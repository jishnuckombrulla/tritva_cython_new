import os 
import sys
import json 
import time 
import multiprocessing

#Add Project to the python path 
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import paho.mqtt.client as mqtt
from config import *
from engine.watch_handler import WatchHandeler
from engine.logger import WatchLogger

topic = f'watch/control/{DEVICE_ID}'
vision_topic = 'model/update'


if __name__ =='__main__':

    # Manager:
    manager = multiprocessing.Manager()
    active_processes = manager.list()
    active_threads = manager.list()
    
    # Flags for flow controll:
    stop_signal = multiprocessing.Event()
    capture_snap = multiprocessing.Event()
    live_snap = multiprocessing.Event() 
    
    # Initilising the Logger:
    logger = WatchLogger.get_logger()


    #Create Camera Handler Instance
    handler = WatchHandeler(active_processes, active_threads, stop_signal, capture_snap, live_snap)
    


    # Function to handle incoming message:
    def on_message(client, userdata, message):
        try:
            def handle_command(command):
                handler.handle_payload(command)
            logger.info(f"Received message on topic: {message.topic}")
            if message.topic in [topic, vision_topic]:
                command = message.payload.decode()
                handle_command(command)
        except Exception as e:
            logger.error(f"Error in on_message: {e}")
                

    # Define the callback for when the client connects to the broker
    def on_connect(client, userdata, flags, rc):
        try:
            if rc == 0:
                logger.info(f"Connected successfully with result code {rc}")
                # Subscribe to the control topics
                client.subscribe([(topic, 2), (vision_topic, 2)])
            else:
                logger.warning(f"Connection failed with result code {rc}")
        except Exception as e:
            logger.error(f"Error in on_connect: {e}")

    # Define the callback for when a message is published
    def on_publish(client, userdata, mid):
        try:
            logger.info(f"Message published with ID: {mid}")
        except Exception as e:
            logger.error(f"Error in on_publish: {e}")

    # Function to publish status
    def publish_status(message, topic="watch/status/"):
        try:
            client.publish(topic, json.dumps(message))
            logger.info(f"Published status message to topic: {topic}")
        except Exception as e:
            logger.error(f"Error in publish_status: {e}")

    # Function to publish message
    def publish_message(message, topic="watch/result/"):
        try:
            client.publish(topic, json.dumps(message))
            logger.info(f"Published result message to topic: {topic}")
        except Exception as e:
            logger.error(f"Error in publish_message: {e}")

    # Create a new MQTT client instance
    client = mqtt.Client()

    # Assign callbacks
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_publish = on_publish

    # Connect to the broker
    try:
        client.connect(MQTT_BROKER, MQTT_PORT)
    except Exception as e:
        logger.error(f"Error connecting to broker: {e}")

    # Start the client loop in a separate thread
    try:
        client.loop_start()
    except Exception as e:
        logger.error(f"Error starting client loop: {e}")

    # Keep the script running to receive messages
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Exiting...")
    except Exception as e:
        logger.error(f"Unexpected error in main loop: {e}")
    finally:
        try:
            client.loop_stop()
            client.disconnect()
        except Exception as e:
            logger.error(f"Error stopping client loop or disconnecting: {e}")

