#!/usr/bin/python
# -*- coding: utf-8 -*-
import numpy as np
import cv2
import socket
import os
import io
import sys
import time
from threading import Timer, Thread
from PIL import Image
import string

from Command import COMMAND as cmd
from Client_Ui import Ui_Client
from car_client import CarClient
from skills.spin import Spin
from skills.circle import Circle
from skills.find_object import FindRedBall, detect_any_ball, detect_person, is_person_close, set_save_frames
from skills.follow_person import FollowPerson
from skills.read_command import ReadCommand

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

WORKSPACE_HEIGHT = 400  # px of design space below the 762x610 layout, reserved for new controls

# Match the clockwise QTransform rotation applied to the displayed video.
CV_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

_app_nap_activity = None

def disable_app_nap():
    # App Nap throttles timers and networking when the window is not frontmost, which stalls the video.
    global _app_nap_activity
    if sys.platform != 'darwin' or _app_nap_activity:
        return
    try:
        import ctypes, ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library('objc'))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library('Foundation'))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        msg_send_addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value

        def send(restype, argtypes, receiver, selector, *args):
            fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(msg_send_addr)
            return fn(receiver, objc.sel_registerName(selector), *args)

        info = send(ctypes.c_void_p, [], objc.objc_getClass(b'NSProcessInfo'), b'processInfo')
        reason = send(ctypes.c_void_p, [ctypes.c_char_p], objc.objc_getClass(b'NSString'),
                      b'stringWithUTF8String:', b'Live robot car video')
        # NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
        options = 0x00EFFFFF | 0xFF00000000
        activity = send(ctypes.c_void_p, [ctypes.c_uint64, ctypes.c_void_p], info,
                        b'beginActivityWithOptions:reason:', options, reason)
        _app_nap_activity = send(ctypes.c_void_p, [], activity, b'retain')
    except Exception as e:
        print(f"Could not disable App Nap: {e}")

class mywindow(QWidget, Ui_Client):
    frame_ready = pyqtSignal(QImage)
    power_ready = pyqtSignal(int)
    status_changed = pyqtSignal(str)

    def __init__(self):
        super(mywindow, self).__init__()
        self.setupUi(self)

        # Parent new buttons to self.workspace; it is part of the design size, so it scales with the window.
        ui_height = self.height()
        self.resize(self.width(), ui_height + WORKSPACE_HEIGHT)
        self.workspace = QtWidgets.QWidget(self)
        self.workspace.setGeometry(0, ui_height, self.width(), WORKSPACE_HEIGHT)

        self.workspace_separator = QtWidgets.QFrame(self.workspace)
        self.workspace_separator.setGeometry(0, 0, self.width(), 2)
        self.workspace_separator.setStyleSheet("background:#AAAAAA;")

        self.Btn_SpinLeft = QtWidgets.QPushButton("Spin Left", self.workspace)
        self.Btn_SpinLeft.setGeometry(10, 10, 90, 30)
        self.Btn_SpinRight = QtWidgets.QPushButton("Spin Right", self.workspace)
        self.Btn_SpinRight.setGeometry(110, 10, 90, 30)
        self.Btn_CircleLeft = QtWidgets.QPushButton("Circle Left", self.workspace)
        self.Btn_CircleLeft.setGeometry(210, 10, 90, 30)
        self.Btn_CircleRight = QtWidgets.QPushButton("Circle Right", self.workspace)
        self.Btn_CircleRight.setGeometry(310, 10, 90, 30)
        self.Btn_FindBall = QtWidgets.QPushButton("Find Red Ball", self.workspace)
        self.Btn_FindBall.setGeometry(410, 10, 100, 30)
        self.Btn_FindAnyBall = QtWidgets.QPushButton("Find Any Ball", self.workspace)
        self.Btn_FindAnyBall.setGeometry(520, 10, 100, 30)
        self.Btn_FindPerson = QtWidgets.QPushButton("Find Person", self.workspace)
        self.Btn_FindPerson.setGeometry(630, 10, 100, 30)
        self.Btn_FollowPerson = QtWidgets.QPushButton("Follow Person", self.workspace)
        self.Btn_FollowPerson.setGeometry(10, 50, 110, 30)
        self.Chk_SaveFrames = QtWidgets.QCheckBox("Save frames", self.workspace)
        self.Chk_SaveFrames.setGeometry(130, 50, 120, 30)
        self.Chk_SaveFrames.toggled.connect(set_save_frames)
        self.Btn_ReadCommand = QtWidgets.QPushButton("Read Command", self.workspace)
        self.Btn_ReadCommand.setGeometry(260, 50, 120, 30)

        self.endChar='\n'
        self.intervalChar='#'
        self.trackFlag=0; self.lightFlag=0; self.commandFlag=1
        self.LED_Flag=0; self.Matrix_Flag=0
        self.ws2812_number=4095
        self.camera_angle=0
        self.W_flag=0

        self.car_image_path = resource_path('image/ESP32_4WD_Car.png')
        self.original_car_pixmap = QPixmap(self.car_image_path)
        self.current_video_source_pixmap = self.original_car_pixmap

        self.label_Video.mouseDoubleClickEvent = self.toggle_video_fullscreen
        self.video_is_fullscreen = False

        self.initial_capture_done = False
        self.aspect_ratio = 0.0
        self.widget_info = {}

        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QPalette.Window, QColor('black'))
        self.setPalette(palette)

        self.IP.setText("192.168.86.111")
        self.IP.setPlaceholderText("IP Address")

        icon_path = resource_path('image/logo_Mini.png')
        self.setWindowIcon(QIcon(icon_path))
        self.update_video_pixmap()

        ipValidator = QRegExpValidator(QRegExp('^((2[0-4]\d|25[0-5]|\d?\d|1\d{2})\.){3}(2[0-4]\d|25[0-5]|[01]?\d\d?)$'))
        self.IP.setValidator(ipValidator)

        self.TCP=CarClient()
        self.servo1=90; self.servo2=90
        self.cam_centered = False
        self.face_defaulted = False

        self.spin_skill = Spin(self.TCP, self.on_spin_state_changed)
        self.Btn_SpinLeft.clicked.connect(lambda: self.spin_skill.toggle(Spin.LEFT))
        self.Btn_SpinRight.clicked.connect(lambda: self.spin_skill.toggle(Spin.RIGHT))

        self.circle_skill = Circle(self.TCP, self.on_circle_state_changed)
        self.Btn_CircleLeft.clicked.connect(lambda: self.circle_skill.toggle(Circle.LEFT))
        self.Btn_CircleRight.clicked.connect(lambda: self.circle_skill.toggle(Circle.RIGHT))

        self.find_ball_skill = FindRedBall(self.TCP, self.on_find_ball_state_changed)
        self.Btn_FindBall.clicked.connect(lambda: self.on_btn_find_ball(self.find_ball_skill))

        self.find_any_ball_skill = FindRedBall(self.TCP, self.on_find_any_ball_state_changed, detect_any_ball)
        self.Btn_FindAnyBall.clicked.connect(lambda: self.on_btn_find_ball(self.find_any_ball_skill))

        self.find_person_skill = FindRedBall(self.TCP, self.on_find_person_state_changed, detect_person, is_person_close)
        self.Btn_FindPerson.clicked.connect(lambda: self.on_btn_find_ball(self.find_person_skill))

        self.follow_person_skill = FollowPerson(self.TCP, self.on_follow_person_state_changed)
        self.Btn_FollowPerson.clicked.connect(lambda: self.on_btn_find_ball(self.follow_person_skill))

        self.read_command_skill = ReadCommand(self.TCP, self.spin_skill, self.circle_skill, self.on_read_command_state_changed)
        self.Btn_ReadCommand.clicked.connect(lambda: self.on_btn_find_ball(self.read_command_skill))

        self.setFocusPolicy(Qt.StrongFocus)
        self.progress_Power.setMinimum(0); self.progress_Power.setMaximum(100)
        self.progress_Power.setValue(100)
        self.progress_Power.setTextVisible(True)
        self.update_battery_style(100)

        self.HSlider_Servo1.setMinimum(0); self.HSlider_Servo1.setMaximum(180)
        self.HSlider_Servo1.setValue(self.servo1)
        self.VSlider_Servo2.setMinimum(80); self.VSlider_Servo2.setMaximum(180)
        self.VSlider_Servo2.setValue(self.servo2)
        self.HSlider_FineServo1.setMinimum(-10); self.HSlider_FineServo1.setMaximum(10); self.HSlider_FineServo1.setValue(0)
        self.HSlider_FineServo2.setMinimum(-10); self.HSlider_FineServo2.setMaximum(10); self.HSlider_FineServo2.setValue(0)

        self.connect_signals()

        self._frame_pending = False
        self.TCP.on_frame = self._decode_frame
        self.TCP.on_message = self._handle_message
        self.TCP.on_status = self.status_changed.emit
        self.frame_ready.connect(self.show_frame)
        self.power_ready.connect(self.set_power)
        self.status_changed.connect(self.on_status_changed)

    def on_spin_state_changed(self, spinning, direction):
        button, label = ((self.Btn_SpinLeft, "Spin Left") if direction == Spin.LEFT
                         else (self.Btn_SpinRight, "Spin Right"))
        button.setText("Stop" if spinning else label)

    def on_circle_state_changed(self, running, direction):
        button, label = ((self.Btn_CircleLeft, "Circle Left") if direction == Circle.LEFT
                         else (self.Btn_CircleRight, "Circle Right"))
        button.setText("Stop" if running else label)

    def on_btn_find_ball(self, skill):
        if not skill.running:
            self.spin_skill.stop()
            self.circle_skill.stop()
            self.find_ball_skill.stop()
            self.find_any_ball_skill.stop()
            self.find_person_skill.stop()
            self.follow_person_skill.stop()
            self.read_command_skill.stop()
            if self.Btn_Video.text() == 'Open Video':
                self.on_btn_video()
        skill.toggle()

    def on_read_command_state_changed(self, running):
        self.Btn_ReadCommand.setText("Stop" if running else "Read Command")

    def on_find_ball_state_changed(self, running):
        self.Btn_FindBall.setText("Stop" if running else "Find Red Ball")

    def on_find_any_ball_state_changed(self, running):
        self.Btn_FindAnyBall.setText("Stop" if running else "Find Any Ball")

    def on_find_person_state_changed(self, running):
        self.Btn_FindPerson.setText("Stop" if running else "Find Person")
        self.raise_camera_for_person(running)

    def on_follow_person_state_changed(self, running):
        self.Btn_FollowPerson.setText("Stop" if running else "Follow Person")
        self.raise_camera_for_person(running)

    def raise_camera_for_person(self, running):
        # One "Up" step while looking for a person, then back to where it was.
        if running:
            self.servo2_before_person = self.servo2
            self.on_btn_Up()
        else:
            self.servo2 = self.servo2_before_person
            self.VSlider_Servo2.setValue(self.servo2)

    def update_battery_style(self, value):
        if value > 60: color = "#4CAF50"
        elif value > 30: color = "#FFC107"
        else: color = "#F44336"
        self.progress_Power.setStyleSheet(f"""
            QProgressBar {{ border: 1px solid #777; border-radius: 4px; text-align: center; background-color: #DDD; color: black; }}
            QProgressBar::chunk {{ background-color: {color}; border-radius: 3px; }}
        """)

    def showEvent(self, event):
        if not self.initial_capture_done:
            self.original_size = self.size()
            self.aspect_ratio = self.original_size.width() / self.original_size.height()
            self.widget_info = {}
            for widget in self.findChildren(QtWidgets.QWidget):
                if widget is self: continue
                font = widget.font()
                font_size = font.pointSize() if font.pointSize() > 0 else font.pixelSize()
                if font_size <= 0: font_size = 9
                self.widget_info[widget] = { 'geometry': widget.geometry(), 'font_size': font_size }
            self.initial_capture_done = True
        super(mywindow, self).showEvent(event)

    def toggle_video_fullscreen(self, event=None):
        self.video_is_fullscreen = not self.video_is_fullscreen

        for widget in self.findChildren(QtWidgets.QWidget):
            if widget.parent() is self and widget is not self.label_Video:
                widget.setVisible(not self.video_is_fullscreen)

        self.resizeEvent(QResizeEvent(self.size(), self.size()))

    def resizeEvent(self, event):
        super(mywindow, self).resizeEvent(event)
        if not self.initial_capture_done:
            return

        if self.video_is_fullscreen:
            self.label_Video.setGeometry(self.rect())
            self.update_video_pixmap()
            return

        window_size = self.size()
        w, h = window_size.width(), window_size.height()
        target_h = w / self.aspect_ratio

        if target_h <= h:
            content_w, content_h = w, int(target_h)
            content_x, content_y = 0, (h - content_h) // 2
        else:
            target_w = h * self.aspect_ratio
            content_w, content_h = int(target_w), h
            content_x, content_y = (w - content_w) // 2, 0

        content_rect = QRect(content_x, content_y, content_w, content_h)
        ratio = content_rect.width() / self.original_size.width()

        for widget, info in self.widget_info.items():
            original_geom = info['geometry']

            if widget.parentWidget() is self:
                new_x = content_rect.x() + int(original_geom.x() * ratio)
                new_y = content_rect.y() + int(original_geom.y() * ratio)
            else:
                new_x = int(original_geom.x() * ratio)
                new_y = int(original_geom.y() * ratio)

            new_w, new_h = int(original_geom.width() * ratio), int(original_geom.height() * ratio)
            widget.setGeometry(new_x, new_y, new_w, new_h)

            try:
                original_font_size = info['font_size']
                font = widget.font()
                new_font_size = int(original_font_size * ratio)
                if new_font_size > 1: font.setPointSize(new_font_size); widget.setFont(font)
            except: pass

            if isinstance(widget, QCheckBox):
                indicator_size = max(10, int(13 * ratio))
                widget.setStyleSheet(f"QCheckBox::indicator {{ width: {indicator_size}px; height: {indicator_size}px; }}")

        self.update_video_pixmap()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.video_is_fullscreen:
            self.toggle_video_fullscreen()
            return

        if event.key() == Qt.Key_Escape and self.isFullScreen():
            self.showNormal()
            return

        if(event.key() == Qt.Key_Up):
            self.on_btn_Up()
        elif(event.key() == Qt.Key_Left):
            self.on_btn_Left()
        elif(event.key() == Qt.Key_Down):
            self.on_btn_Down()
        elif(event.key() == Qt.Key_Right):
            self.on_btn_Right()
        elif(event.key() == Qt.Key_Home):
            self.on_btn_Home()
        elif(event.key() == Qt.Key_R):
            self.on_btn_Light()
        elif(event.key() == Qt.Key_T):
            self.on_btn_Track()
        elif(event.key() == Qt.Key_C):
            self.on_btn_Connect()
        elif(event.key() == Qt.Key_V):
            self.on_btn_video()
        if event.isAutoRepeat(): return
        if event.key() == Qt.Key_W:
            self.on_btn_ForWard();
            self.Key_W=True
        elif event.key() == Qt.Key_S:
            self.on_btn_BackWard();
            self.Key_S=True
        elif event.key() == Qt.Key_A:
            self.on_btn_Turn_Left();
            self.Key_A=True
        elif event.key() == Qt.Key_D:
            self.on_btn_Turn_Right();
            self.Key_D=True
        elif event.key() == Qt.Key_Space:
            self.on_btn_Buzzer();
            self.Key_Space=True

    def connect_signals(self):
        self.HSlider_Servo1.valueChanged.connect(self.Change_Left_Right)
        self.VSlider_Servo2.valueChanged.connect(self.Change_Up_Down)
        self.HSlider_FineServo1.valueChanged.connect(self.Fine_Tune_Left_Right)
        self.HSlider_FineServo2.valueChanged.connect(self.Fine_Tune_Up_Down)
        self.Led_Module.clicked.connect(lambda: self.LedChange(self.Led_Module))
        self.RGB.clicked.connect(lambda: self.LedChange(self.RGB))
        self.checkBox_Led_Mode1.stateChanged.connect(lambda: self.LedChange(self.checkBox_Led_Mode1))
        self.checkBox_Led_Mode2.stateChanged.connect(lambda: self.LedChange(self.checkBox_Led_Mode2))
        self.checkBox_Led_Mode3.stateChanged.connect(lambda: self.LedChange(self.checkBox_Led_Mode3))
        self.checkBox_Led_Mode4.stateChanged.connect(lambda: self.LedChange(self.checkBox_Led_Mode4))
        self.checkBox_Matrix_Mode1.stateChanged.connect(lambda: self.MatrixChange(self.checkBox_Matrix_Mode1))
        self.checkBox_Matrix_Mode2.stateChanged.connect(lambda: self.MatrixChange(self.checkBox_Matrix_Mode2))
        self.checkBox_Matrix_Mode3.stateChanged.connect(lambda: self.MatrixChange(self.checkBox_Matrix_Mode3))
        self.checkBox_Matrix_Mode4.stateChanged.connect(lambda: self.MatrixChange(self.checkBox_Matrix_Mode4))
        self.Track.clicked.connect(self.on_btn_Track)
        self.Light.clicked.connect(self.on_btn_Light)
        self.Btn_ForWard.pressed.connect(self.on_btn_ForWard)
        self.Btn_ForWard.released.connect(self.on_btn_Stop)
        self.Btn_Turn_Left.pressed.connect(self.on_btn_Turn_Left)
        self.Btn_Turn_Left.released.connect(self.on_btn_Stop)
        self.Btn_BackWard.pressed.connect(self.on_btn_BackWard)
        self.Btn_BackWard.released.connect(self.on_btn_Stop)
        self.Btn_Turn_Right.pressed.connect(self.on_btn_Turn_Right)
        self.Btn_Turn_Right.released.connect(self.on_btn_Stop)
        self.Btn_Video.clicked.connect(self.on_btn_video)
        self.Btn_Up.clicked.connect(self.on_btn_Up)
        self.Btn_Left.clicked.connect(self.on_btn_Left)
        self.Btn_Down.clicked.connect(self.on_btn_Down)
        self.Btn_Home.clicked.connect(self.on_btn_Home)
        self.Btn_Right.clicked.connect(self.on_btn_Right)
        self.Btn_Buzzer.pressed.connect(self.on_btn_Buzzer)
        self.Btn_Buzzer.released.connect(self.on_btn_Buzzer)
        self.Btn_Connect.clicked.connect(self.on_btn_Connect)
        self.Btn_Cam_Left.clicked.connect(self.on_btn_Cam_Left)
        self.Btn_Cam_Right.clicked.connect(self.on_btn_Cam_Right)
        self.Btn_Cam_Origin.clicked.connect(self.on_btn_Cam_Origin)
        self.Color_W.textChanged.connect(self.WS2812_Text_Change)
        for i in range(1,13): getattr(self,f"L{i}").clicked.connect(self.WS2812_Calculate)
        self.W.clicked.connect(self.ALL_Click)

    def update_video_pixmap(self):
        pixmap = self.current_video_source_pixmap
        if pixmap and not pixmap.isNull():
            self.label_Video.setPixmap(pixmap.scaled(self.label_Video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def keyReleaseEvent(self, event):
        key_map = {Qt.Key_W: 'Key_W', Qt.Key_S: 'Key_S', Qt.Key_A: 'Key_A', Qt.Key_D: 'Key_D'}
        if event.key() in key_map and not event.isAutoRepeat() and getattr(self, key_map[event.key()], False):
            self.on_btn_Stop(); setattr(self, key_map[event.key()], False)
        if event.key() == Qt.Key_Space and not event.isAutoRepeat() and getattr(self, 'Key_Space', False):
            self.on_btn_Buzzer(); self.Key_Space = False

    def on_btn_Connect(self):
        if self.Btn_Connect.text() == "Connect":
            self.h = self.IP.text()
            if self.h:
                self.TCP.start(self.h)
                self.Btn_Connect.setText("Disconnect")
                print('Server address:' + str(self.h) + '\n')
        else:
            self.Btn_Connect.setText("Connect")
            self.Btn_Video.setText('Open Video')
            self.TCP.set_video(False)
            self.spin_skill.stop()
            self.circle_skill.stop()
            self.find_ball_skill.stop()
            self.find_any_ball_skill.stop()
            self.find_person_skill.stop()
            self.follow_person_skill.stop()
            self.read_command_skill.stop()
            self.TCP.stop()
            self.current_video_source_pixmap = self.original_car_pixmap
            self.update_video_pixmap()

    def on_btn_video(self):
        if self.Btn_Video.text()=='Open Video':
            self.Btn_Video.setText('Close Video')
            self.TCP.set_video(True)
        else:
            self.Btn_Video.setText('Open Video')
            self.TCP.set_video(False)
            self.current_video_source_pixmap = self.original_car_pixmap
            self.update_video_pixmap()

    def on_btn_ForWard(self):
        if self.commandFlag: self.TCP.sendData(f"{cmd.CMD_MOTOR}#2500#2500#2500#2500\n")

    def on_btn_Turn_Left(self):
        if self.commandFlag: self.TCP.sendData(f"{cmd.CMD_MOTOR}#-2500#-2500#2500#2500\n")

    def on_btn_BackWard(self):
        if self.commandFlag: self.TCP.sendData(f"{cmd.CMD_MOTOR}#-2500#-2500#-2500#-2500\n")

    def on_btn_Turn_Right(self):
        if self.commandFlag: self.TCP.sendData(f"{cmd.CMD_MOTOR}#2500#2500#-2500#-2500\n")

    def on_btn_Stop(self):
        if self.commandFlag: self.TCP.send_motor_stop()

    def on_btn_Buzzer(self):
        if self.commandFlag:
            if self.Btn_Buzzer.text()=='Buzzer': self.TCP.sendData(f"{cmd.CMD_BUZZER}#1#2000\n"); self.Btn_Buzzer.setText('Noise')
            else: self.TCP.sendData(f"{cmd.CMD_BUZZER}#0\n"); self.Btn_Buzzer.setText('Buzzer')

    def on_btn_Up(self):
        self.servo2 = min(180, self.servo2 + 10);
        self.VSlider_Servo2.setValue(self.servo2)

    def on_btn_Left(self):
        self.servo1 = max(0, self.servo1 - 10);
        self.HSlider_Servo1.setValue(self.servo1)

    def on_btn_Down(self):
        self.servo2 = max(80, self.servo2 - 10);
        self.VSlider_Servo2.setValue(self.servo2)

    def on_btn_Right(self):
        self.servo1 = min(180, self.servo1 + 10);
        self.HSlider_Servo1.setValue(self.servo1)

    def on_btn_Home(self):
        self.servo1, self.servo2 = 90, 90;
        self.HSlider_Servo1.setValue(self.servo1);
        self.VSlider_Servo2.setValue(self.servo2)

    def on_btn_Cam_Left(self):
        self.camera_angle = (self.camera_angle - 90) % 360

    def on_btn_Cam_Right(self):
        self.camera_angle = (self.camera_angle + 90) % 360

    def on_btn_Cam_Origin(self):
        self.camera_angle = 0

    def Change_Left_Right(self):
        self.servo1=self.HSlider_Servo1.value();
        self.label_Servo1.setText(f"{self.servo1}");
        self.send_servo_command()

    def Change_Up_Down(self):
        self.servo2=self.VSlider_Servo2.value();
        self.label_Servo2.setText(f"{self.servo2}");
        self.send_servo_command()

    def Fine_Tune_Left_Right(self):
        self.label_FineServo1.setText(str(self.HSlider_FineServo1.value()));
        self.send_servo_command()

    def Fine_Tune_Up_Down(self):
        self.label_FineServo2.setText(str(self.HSlider_FineServo2.value()));
        self.send_servo_command()

    def send_servo_command(self):
        if self.commandFlag:
            s1_val = self.servo1 + self.HSlider_FineServo1.value()
            s2_val = self.servo2 + self.HSlider_FineServo2.value()
            self.TCP.sendData(f"{cmd.CMD_SERVO}#0#{180-s1_val}\n")
            self.TCP.sendData(f"{cmd.CMD_SERVO}#1#{s2_val}\n")

    def on_btn_Track(self):
        if self.commandFlag:
            self.trackFlag = 1 - self.trackFlag;
            self.lightFlag = 0;
            self.Light.setText("Light off");
            self.Track.setText("Track on" if self.trackFlag else "Track off");
            self.TCP.sendData(f"{cmd.CMD_TRACK}#{self.trackFlag}\n")

    def on_btn_Light(self):
        if self.commandFlag:
            self.lightFlag = 1 - self.lightFlag;
            self.trackFlag = 0;
            self.Track.setText("Track off");
            self.Light.setText("Light on" if self.lightFlag else "Light off");
            self.TCP.sendData(f"{cmd.CMD_LIGHT}#{self.lightFlag}\n")

    def WS2812_Text_Change(self):
        try: w = int(self.Color_W.text()) if self.Color_W.text() else 0
        except ValueError: w = 0
        w = min(max(w, 0), 4095)
        for i in range(1, 13): getattr(self, f"L{i}").setChecked(bool(w&(1<<(i-1))))

    def WS2812_Calculate(self):
        num = sum(1 << (i-1) for i in range(1, 13) if getattr(self, f"L{i}").isChecked())
        self.ws2812_number = num
        self.Color_W.setText(str(num))

    def ALL_Click(self):
        self.W_flag = not self.W_flag
        is_checked = self.W_flag == 0
        for i in range(1, 13): getattr(self, f"L{i}").setChecked(is_checked)
        self.WS2812_Calculate()

    def LedChange(self, b):
        if b is self.RGB:
            color = QColorDialog.getColor();
            if color.isValid(): self.Color_R.setText(str(color.red())); self.Color_G.setText(str(color.green())); self.Color_B.setText(str(color.blue()))
        elif b is self.Led_Module and self.commandFlag:
            self.TCP.sendData(f"{cmd.CMD_LED}#{self.Color_W.text()}#{self.Color_R.text()}#{self.Color_G.text()}#{self.Color_B.text()}\n")
        elif b.isCheckable() and self.commandFlag:
            checks, mode_map = ({self.checkBox_Led_Mode1, self.checkBox_Led_Mode2, self.checkBox_Led_Mode3, self.checkBox_Led_Mode4},
                              {self.checkBox_Led_Mode1: "2", self.checkBox_Led_Mode2: "3", self.checkBox_Led_Mode3: "4", self.checkBox_Led_Mode4: "5"})
            if b in checks:
                if b.isChecked(): [chk.setChecked(False) for chk in checks if chk is not b]; self.TCP.sendData(f"{cmd.CMD_LED_MOD}#{mode_map[b]}\n")
                else: self.TCP.sendData(f"{cmd.CMD_LED_MOD}#0\n")

    def MatrixChange(self, b):
        if self.commandFlag:
            checks, mode_map = ({self.checkBox_Matrix_Mode1, self.checkBox_Matrix_Mode2, self.checkBox_Matrix_Mode3, self.checkBox_Matrix_Mode4},
                              {self.checkBox_Matrix_Mode1: "1", self.checkBox_Matrix_Mode2: "2", self.checkBox_Matrix_Mode3: "3", self.checkBox_Matrix_Mode4: "6"})
            if b in checks:
                if b.isChecked(): [chk.setChecked(False) for chk in checks if chk is not b]; self.TCP.sendData(f"{cmd.CMD_MATRIX_MOD}#{mode_map[b]}\n")
                else: self.TCP.sendData(f"{cmd.CMD_MATRIX_MOD}#0\n")

    def _decode_frame(self, jpg):
        # Runs on the network thread. Drop frames while the UI is still drawing so latency never builds up.
        ball_skill = next((s for s in (self.find_ball_skill, self.find_any_ball_skill, self.find_person_skill,
                                         self.follow_person_skill, self.read_command_skill) if s.running), None)
        if self._frame_pending and not ball_skill:
            return
        img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        if ball_skill:
            angle = self.camera_angle
            ball_skill.feed_frame(cv2.rotate(img, CV_ROTATIONS[angle]) if angle else img)
        if self._frame_pending:
            return
        h, w = img.shape[:2]
        q_img = QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888).copy()
        self._frame_pending = True
        self.frame_ready.emit(q_img)

    def show_frame(self, q_img):
        self._frame_pending = False
        if not self.TCP.video_enabled:
            return
        if self.camera_angle:
            q_img = q_img.transformed(QTransform().rotate(self.camera_angle), Qt.SmoothTransformation)
        self.current_video_source_pixmap = QPixmap.fromImage(q_img)
        self.update_video_pixmap()

    def _handle_message(self, line):
        # Runs on the network thread; widgets are only touched via signals.
        parts = line.split(self.intervalChar)
        if parts[0] == cmd.CMD_POWER and len(parts) > 1:
            try:
                val = float(parts[1])
            except ValueError:
                return
            p = int((val - 7.0) / 1.4 * 100) if val >= 7 else 0
            self.power_ready.emit(min(p, 100))

    def set_power(self, value):
        self.progress_Power.setValue(value)
        self.update_battery_style(value)

    def on_status_changed(self, status):
        self.setWindowTitle(f"Freenove - {status}")
        # The car reboots on every reconnect and resets its servos, so re-apply the app's camera position.
        if status == 'connected':
            if not self.cam_centered:
                # Physical center is one "Right" step off 90; nudge once per session (later reconnects re-apply it).
                self.cam_centered = True
                self.on_btn_Right()
            else:
                self.send_servo_command()
            self.apply_matrix_face()

    def apply_matrix_face(self):
        checks = (self.checkBox_Matrix_Mode1, self.checkBox_Matrix_Mode2, self.checkBox_Matrix_Mode3, self.checkBox_Matrix_Mode4)
        if not self.face_defaulted:
            self.face_defaulted = True
            if not self.checkBox_Matrix_Mode4.isChecked():
                # stateChanged -> MatrixChange sends the mode and unchecks the others.
                self.checkBox_Matrix_Mode4.setChecked(True)
                return
        # The car resets on reconnect, so re-send whichever face is selected.
        current = next((c for c in checks if c.isChecked()), None)
        if current:
            self.MatrixChange(current)

    def closeEvent(self, event):
        self.TCP.stop()
        event.accept(); os._exit(0)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    disable_app_nap()
    window = mywindow()
    screen = app.primaryScreen()
    # availableGeometry().top() is the first row below the macOS menu bar; y=0 would be clamped to it anyway.
    window.move(screen.geometry().width() // 2, screen.availableGeometry().top())
    window.show()
    sys.exit(app.exec_())