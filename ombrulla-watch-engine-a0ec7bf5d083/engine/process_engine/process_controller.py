
# Import Modules:
from config import *
from engine.logger import WatchLogger
from process_engine.process_splitter import Splitter
# from process_engine.z_splitter_v1 import Splitter

# Importing the Package:
import psutil
from multiprocessing.synchronize import Event

class FeedProcessing:

    def __init__(self,mqtt, active_processes:list, active_threads:list,  stop_signal:Event, snap:Event, live_snap:Event):
        self.active_processes = active_processes
        self.active_threads = active_threads
        self.stop_signal = stop_signal
        self.snap = snap
        self.live_snap = live_snap
        self.logger = WatchLogger.get_logger()
        self.splitter = Splitter(self.active_processes, self.stop_signal, self.snap, self.live_snap)
        self.mqtt = mqtt
    
    # Function to build the Status:
    def build_status(self, deviceid, watch_id, request_id, status, reason=None):
        try:
            status_dict = {
                "device_id": deviceid,
                "watch_id": watch_id,
                "request_id": request_id,
                "status": status
            }
            if reason:
                status_dict["reason"] = reason
            return status_dict
        except Exception as e:
            self.logger.error(f"Error in build_status: {e}")
            raise

    # Function to build the Result:
    def build_result(self, request_id, watch_id, status, ack_id, payload):
        try:
            return {
                "result_type": status,
                "request_id": request_id,
                "watch_id": watch_id,
                "result": [
                    {
                        "ack_id": ack_id,
                        "payload": payload
                    }
                ]
            }
        except Exception as e:
            self.logger.error(f"Error in build_result: {e}")
            raise
        
    # Main function to stop:
    def stop_inferencing(self):
        try:
            self._set_stop_signal()
            self.logger.info(f"The no of processes existing the system :- {len(self.active_processes)}")
            if not self._has_active_processes():
                return  # Exit early if no processes are running
            self._handle_active_processes()
        except Exception as e:
            self.logger.error(f"Exception in stop_inferencing: {e}")

    # Sets the stop signal and logs its status.
    def _set_stop_signal(self):
        self.stop_signal.set()
        self.logger.info(f"Stop signal status: {self.stop_signal.is_set()}")

    # Checks if there are any active processes."""
    def _has_active_processes(self) -> bool:
        if not self.active_processes:
            self.logger.info("No active processes to stop.")
            return False
        return True
    
    # Function to check Active Process:
    def _has_active_processes(self) -> bool:
        self._refresh_active_processes()  # Clean up terminated processes
        if not self.active_processes:
            self.logger.info("No active processes to stop.")
            return False
        return True
    
    
    # Remove any processes from active_processes list that are no longer running.
    def _refresh_active_processes(self):
        for pid in list(self.active_processes):  # Create a copy for safe iteration
            try:
                process = psutil.Process(pid)
                if not process.is_running():
                    self.logger.info(f"Process {pid} not running. Removing from active list.")
                    self.active_processes.remove(pid)
            except psutil.NoSuchProcess:
                self.logger.info(f"Process {pid} does not exist. Removing from active list.")
                self.active_processes.remove(pid)
            except psutil.AccessDenied:
                self.logger.warning(f"Access denied to check process {pid}. Skipping.")
            except Exception as e:
                self.logger.error(f"Unexpected error while refreshing process {pid}: {e}")

    # Iterates over active processes and handles each."""
    def _handle_active_processes(self):
        for pid in list(self.active_processes):
            self._process_handler(pid)
        if not self.active_processes:
            self.logger.info("All active processes have been waited for and terminated.")

    # Handles a single process by waiting, terminating, and cleaning it.
    def _process_handler(self, pid: int):
        try:
            process = psutil.Process(pid)
            self._log_process_status(process)
            self._wait_and_terminate(process)
            self._cleanup_process(pid)
        except (psutil.AccessDenied, psutil.NoSuchProcess) as e:
            self.logger.warning(f"Process {pid} exception: {e}")
        except Exception as e:
            self.logger.error(f"Error while handling process {pid}: {e}")

    # Logs the status of a process 
    def _log_process_status(self, process: psutil.Process):
        self.logger.info(f"Handling process {process.pid}, is_running: {process.is_running()}")

    # Waits for the process to finish naturally, and terminates if needed.
    def _wait_and_terminate(self, process: psutil.Process, time_out:int = 2):
        try:
            # Try to wait for the process to finish naturally (with a timeout)
            if process.is_running():
                process.wait(timeout=time_out)  # Wait for up to 5 seconds
            if process.is_running():  # If the process is still running, terminate it
                self.logger.warning(f"Process {process.pid} still running, attempting to terminate.")
                process.terminate()
                try:
                    process.wait(timeout=time_out)  # Wait again after termination
                    self.logger.info(f"Process {process.pid} terminated successfully.")
                except psutil.TimeoutExpired:
                    self.logger.error(f"Timeout while waiting for process {process.pid} to terminate.")
                    process.kill()  # Forcefully kill the process if termination times out
                    self.logger.info(f"Process {process.pid} forcefully killed.")
                except psutil.NoSuchProcess:
                    self.logger.error(f"Process {process.pid} no longer exists.")
        except psutil.NoSuchProcess:
            self.logger.warning(f"Process {process.pid} already terminated or no longer exists.")
        except psutil.AccessDenied:
            self.logger.error(f"Access denied to terminate process {process.pid}.")
        except Exception as e:
            self.logger.error(f"Unexpected error while handling process {process.pid}: {e}")
    
    # Removes the process from the active list and clears threads."""
    def _cleanup_process(self, pid: int):
        try:
            self.active_processes.remove(pid)
            self.logger.info(f"Process {pid} removed from active list.")
            if self.active_threads:
                self.active_threads.clear()
                self.logger.info("Active threads cleared.")
        except Exception as e:
            self.logger.error(f"Error while cleaning up process {pid}: {e}")

    # Function to do cam processing:
    def cam_processing(self, sources: list, device_id: str, watch_id: str, request_id: str, stream: int, item_name:str):
        try:
            message = self.splitter.multi_inferencing(sources, device_id, watch_id, request_id, stream, item_name)
            return message
        except Exception as e:
            self.logger.error(f"Error in cam_processing: {e}")
            raise
        
        
        

    
  
