import sys
import cv2
import numpy as np
from ctypes import *
from multiprocessing.synchronize import Event, Barrier


# from MvCameraControl_class import *
# sys.path.append(r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport")


# Assume FrameYielder interface is defined elsewhere
from .parent_yielder import FrameYielder
from .MvImport.MvCameraControl_class import *
from engine.logger import WatchLogger


class MVCHandler(FrameYielder):
    
    def __init__(self, stop_signal:Event):
        self.g_bExit = False
        self.cam = None
        self.data_buf = None
        self.stop_signal = stop_signal
        self.logger = WatchLogger.get_logger()

    # Enumerate available camera devices and map them by IP or unique identifier.
    def enumerate_devices(self):
        device_list = MV_CC_DEVICE_INFO_LIST()
        tlayer_type = MV_GIGE_DEVICE | MV_USB_DEVICE
        ret = MvCamera.MV_CC_EnumDevices(tlayer_type, device_list)
        if ret != 0:
            print(f"Enum devices failed with error code: [0x{ret:x}]")
            sys.exit()
        if device_list.nDeviceNum == 0:
            print("No devices found.")
            sys.exit()
        device_ip_map = {}
        for i in range(device_list.nDeviceNum):
            mvcc_dev_info = cast(device_list.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            if mvcc_dev_info.nTLayerType == MV_GIGE_DEVICE:
                nip1 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0xff000000) >> 24
                nip2 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x00ff0000) >> 16
                nip3 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x0000ff00) >> 8
                nip4 = mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x000000ff
                ip_address = f"{nip1}.{nip2}.{nip3}.{nip4}"
                device_ip_map[ip_address] = i
        return device_list, device_ip_map
    
    
    # Connect to the device specified by `nConnectionNum` in the device list.
    def connect_device(self, device_list, nConnectionNum):
        if int(nConnectionNum) >= device_list.nDeviceNum:
            print("Invalid connection number.")
            sys.exit()
        self.cam = MvCamera()
        stDeviceList = cast(device_list.pDeviceInfo[int(nConnectionNum)], POINTER(MV_CC_DEVICE_INFO)).contents
        ret = self.cam.MV_CC_CreateHandle(stDeviceList)
        if ret != 0:
            print(f"Failed to create handle with error code: [0x{ret:x}]")
            sys.exit()
        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            print(f"Failed to open device with error code: [0x{ret:x}]")
            sys.exit()
        self.configure_camera(stDeviceList)
        self.data_buf = (c_ubyte * self.nPayloadSize)()
    
    
    # Configure camera settings for optimal frame acquisition.
    def configure_camera(self, stDeviceList):
        if stDeviceList.nTLayerType == MV_GIGE_DEVICE:
            nPacketSize = self.cam.MV_CC_GetOptimalPacketSize()
            if int(nPacketSize) > 0:
                ret = self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", nPacketSize)
                if ret != 0:
                    print(f"Warning: Setting packet size failed with error code [0x{ret:x}]")
        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        stParam = MVCC_INTVALUE()
        memset(byref(stParam), 0, sizeof(MVCC_INTVALUE))
        ret = self.cam.MV_CC_GetIntValue("PayloadSize", stParam)
        if ret != 0:
            print(f"Failed to get payload size with error code: [0x{ret:x}]")
            sys.exit()
        self.nPayloadSize = stParam.nCurValue
        self.cam.MV_CC_StartGrabbing()
    
    
    # Disconnect the camera device.
    def disconnect_device(self):
        if self.cam:
            self.cam.MV_CC_StopGrabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.cam = None
            print("Device disconnected")

    
    
    # Internal method to yield frames after connecting to a device.
    def frame_grabber(self, connection_string):
        device_list, device_ip_map = self.enumerate_devices()
        if connection_string not in device_ip_map:
            print("Device with given IP not found.")
            return
        nConnectionNum = device_ip_map[connection_string]
        self.connect_device(device_list, nConnectionNum)
        stFrameInfo = MV_FRAME_OUT_INFO_EX()
        memset(byref(stFrameInfo), 0, sizeof(stFrameInfo))
        while not self.g_bExit:
            ret = self.cam.MV_CC_GetOneFrameTimeout(self.data_buf, self.nPayloadSize, stFrameInfo, 1000)
            if ret == 0:
                img = np.frombuffer(bytes(self.data_buf), np.uint8).reshape((stFrameInfo.nHeight, stFrameInfo.nWidth, 1))
                img = cv2.cvtColor(img, cv2.COLOR_BAYER_GB2RGB)
                yield img
            else:
                print(f"No data received [0x{ret:x}]")
                

    # Main yield frame function:
    def yield_frames(self, connection_string):
        try:
            for frame in self.frame_grabber(connection_string):
                if self.stop_signal.is_set():
                    self.stop_grabbing()
                    break
                yield frame
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_grabbing()
            cv2.destroyAllWindows()
                

    # Stop grabbing frames and disconnect the device.
    def stop_grabbing(self):
        self.g_bExit = True
        if self.cam:
            self.cam.MV_CC_StopGrabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.cam = None
            print("Stopped grabbing and disconnected")




