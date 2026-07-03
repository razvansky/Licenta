#!/usr/bin/env python3


import time
import threading
import queue
import tkinter as tk
from tkinter import ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk
import serial

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    raise SystemExit("lipseste tflite_runtime ")


# -------------------- CONFIG --------------------
SERIAL_PORT = "/dev/ttyUSB0"   
BAUD = 115200

MODEL_PATH = "/home/pi/Desktop/licenta/modele/waste_sorter_bun_v2.tflite"


LABELS = ["hartie", "metal", "plastic", "unknown"]

# Camera
CAM_INDEX = 0
CAM_W, CAM_H = 640, 480

# crop coordonate (x, y, w, h)
ROI = (180, 80, 264, 264)

# ESP ultrasonic limita
ESP_STOP_DISTANCE_CM = 8.0

# Decizie
THRESH_UNKNOWN = 0.65
SEND_COOLDOWN_S = 1.0   


# -------------------- PREPROCESS --------------------
def mobilenetv2_preprocess(rgb_uint8: np.ndarray) -> np.ndarray:
    x = rgb_uint8.astype(np.float32)
    x = (x / 127.5) - 1.0
    return x


def softmax_if_needed(y: np.ndarray) -> np.ndarray:
    y = y.astype(np.float32).ravel()
    s = float(np.sum(y))
    looks_like_probs = (0.95 <= s <= 1.05) and np.all(y >= 0.0) and np.all(y <= 1.0)
    if looks_like_probs:
        return y
    e = np.exp(y - np.max(y))
    return e / np.sum(e)


def crop_roi_rgb(frame_bgr: np.ndarray, roi) -> np.ndarray:
    x, y, w, h = roi
    x = max(0, min(x, frame_bgr.shape[1] - 1))
    y = max(0, min(y, frame_bgr.shape[0] - 1))
    w = max(1, min(w, frame_bgr.shape[1] - x))
    h = max(1, min(h, frame_bgr.shape[0] - y))
    crop_bgr = frame_bgr[y:y+h, x:x+w]
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)


def parse_us_cm(line: str) -> Optional[float]:
    l = line.strip().lower()
    if not l.startswith("us:"):
        return None
    try:
        cleaned = l.replace("cm", "").replace(":", " ")
        parts = cleaned.split()
        for p in parts:
            if any(ch.isdigit() for ch in p):
                return float(p)
    except Exception:
        return None
    return None


def is_esp_waiting_for_class(line: str, stop_cm: float) -> bool:
    l = line.lower()
    if "us stop" in l:
        return True
    cm = parse_us_cm(line)
    if cm is not None and cm > 0 and cm < stop_cm:
        return True
    return False


def wait_for_esp_ready(ser: serial.Serial, timeout_s: float = 5.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line and ("esp8266" in line.lower()):
                return True
        else:
            time.sleep(0.02)
    return False


# -------------------- GUI --------------------
class SorterApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sistem de sortare deseuri reciclabile")

        # State
        self.running = True
        self.started = False
        self.waiting_for_class = False
        self.last_send_ts = 0.0

        self.last_prediction = "-"
        self.last_conf = 0.0
        self.esp_status = "Deconectat"
        self.last_us_cm = None

        # Mode
        self.mode = tk.StringVar(value="auto")  # "auto" or "manual"

        # queue ESP 
        self.esp_queue: "queue.Queue[str]" = queue.Queue()

        # --- Serial ---
        self.ser = None
        self._open_serial()

        # --- TFLite ---
        self.interpreter = Interpreter(model_path=MODEL_PATH)
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        out = self.interpreter.get_output_details()[0]
        self.in_idx = inp["index"]
        self.out_idx = out["index"]
        self.in_shape = inp["shape"]
        self.in_dtype = inp["dtype"]
        _, self.in_h, self.in_w, _ = self.in_shape

        # --- Camera ---
        self.cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("Nu s-a putut deschide camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        for _ in range(10):
            self.cap.read()

        # --- UI ---
        self._build_ui()

        # Start background serial reader
        self.serial_thread = threading.Thread(target=self._serial_reader_loop, daemon=True)
        self.serial_thread.start()

        # Tk update loop
        self.root.after(10, self._update_loop)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- Serial ----------
    def _open_serial(self):
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0.05)
            try:
                self.ser.setDTR(False)
                self.ser.setRTS(False)
            except Exception:
                pass
            time.sleep(1.5)
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            self.esp_status = "Conectat"
        except Exception as e:
            self.ser = None
            self.esp_status = f"ERROR: {e}"

    def _serial_reader_loop(self):
        while self.running:
            if self.ser is None:
                time.sleep(0.5)
                continue
            try:
                if self.ser.in_waiting:
                    raw = self.ser.readline()
                    if raw:
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if line:
                            self.esp_queue.put(line)
                else:
                    time.sleep(0.01)
            except Exception as e:
                self.esp_queue.put(f"[Serial error] {e}")
                time.sleep(0.2)

    # ---------- UI ----------
    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")

        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)

        # Panel video
        self.video_label = ttk.Label(main)
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Panel dreapta
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="ns", padx=(10, 0))
        right.columnconfigure(0, weight=1)

        self.btn_start = ttk.Button(right, text="START (send 'x')", command=self.on_start)
        self.btn_start.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        # Selector mod
        mode_box = ttk.LabelFrame(right, text="Mod")
        mode_box.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ttk.Radiobutton(mode_box, text="Auto (model)", value="auto", variable=self.mode).grid(row=0, column=0, sticky="w", padx=8, pady=4)
        ttk.Radiobutton(mode_box, text="Manual (butoane)", value="manual", variable=self.mode).grid(row=1, column=0, sticky="w", padx=8, pady=4)

        # Butoane pentru mod manual
        btns = ttk.LabelFrame(right, text="Manual send")
        btns.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        btns.columnconfigure((0, 1), weight=1)

        ttk.Button(btns, text="metal", command=lambda: self.manual_send("metal")).grid(row=0, column=0, sticky="ew", padx=(8, 4), pady=4)
        ttk.Button(btns, text="hartie", command=lambda: self.manual_send("hartie")).grid(row=0, column=1, sticky="ew", padx=(4, 8), pady=4)
        ttk.Button(btns, text="plastic", command=lambda: self.manual_send("plastic")).grid(row=1, column=0, sticky="ew", padx=(8, 4), pady=4)
        ttk.Button(btns, text="unknown", command=lambda: self.manual_send("unknown")).grid(row=1, column=1, sticky="ew", padx=(4, 8), pady=4)

        self.var_serial = tk.StringVar(value=f"Serial: {SERIAL_PORT} @ {BAUD}")
        ttk.Label(right, textvariable=self.var_serial).grid(row=3, column=0, sticky="w")

        self.var_esp = tk.StringVar(value="ESP: " + self.esp_status)
        ttk.Label(right, textvariable=self.var_esp).grid(row=4, column=0, sticky="w", pady=(6, 0))

        self.var_state = tk.StringVar(value="Stare: inactiv")
        ttk.Label(right, textvariable=self.var_state).grid(row=5, column=0, sticky="w", pady=(6, 0))

        self.var_us = tk.StringVar(value="US: - cm")
        ttk.Label(right, textvariable=self.var_us).grid(row=6, column=0, sticky="w", pady=(2, 0))

        self.var_pred = tk.StringVar(value="Prediction: -")
        ttk.Label(right, textvariable=self.var_pred).grid(row=7, column=0, sticky="w", pady=(6, 0))

        self.var_conf = tk.StringVar(value="Confidence: -")
        ttk.Label(right, textvariable=self.var_conf).grid(row=8, column=0, sticky="w", pady=(2, 10))

        ttk.Label(right, text="ESP Log:").grid(row=9, column=0, sticky="w")
        self.txt_log = tk.Text(right, width=44, height=18, wrap="word")
        self.txt_log.grid(row=10, column=0, sticky="nsew", pady=(4, 0))
        self.txt_log.configure(state="disabled")

    def _append_log(self, line: str):
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", line + "\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    # ---------- Actiuni ----------
    def on_start(self):
        if self.ser is None:
            self._append_log("[PY] Eroare: serial nu e conectat.")
            return

        self._append_log("[PY] Asteptare esp...")
        ok = wait_for_esp_ready(self.ser, timeout_s=5.0)
        self._append_log(f"[PY] ESP: {ok}")

        try:
            self.ser.write(b"x")
            self.ser.flush()
            self.started = True
            self.var_state.set("Stare: pornit (trimis 'x')")
            self._append_log("[PY] Trimis: x")
        except Exception as e:
            self._append_log(f"[PY] Eroare la trimitire x: {e}")

    def _send_class(self, label: str):
        if self.ser is None:
            self._append_log("[PY] Eroare: Serial nu e conectat.")
            return
        msg = (label.strip() + "\n").encode("utf-8")
        try:
            self.ser.write(msg)
            self.ser.flush()
            self._append_log(f"[PY] Trimis: {label}")
        except Exception as e:
            self._append_log(f"[PY] Trimis eroare: {e}")

    def manual_send(self, label: str):
        
        self.last_prediction = label
        self.last_conf = 1.0
        self.var_pred.set(f"Prediction: {label} (manual)")
        self.var_conf.set("Confidence: 1.00")
        self._send_class(label)
        self.waiting_for_class = False
        self.var_state.set("Stare: manual class")

    def _run_model(self, frame_bgr: np.ndarray):
        rgb = crop_roi_rgb(frame_bgr, ROI)
        rgb_resized = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)

        if self.in_dtype == np.float32:
            x_in = mobilenetv2_preprocess(rgb_resized)
        else:
            x_in = rgb_resized.astype(self.in_dtype)

        x_in = np.expand_dims(x_in, axis=0)

        self.interpreter.set_tensor(self.in_idx, x_in)
        self.interpreter.invoke()

        y = np.squeeze(self.interpreter.get_tensor(self.out_idx))
        y = softmax_if_needed(y)

        top_i = int(np.argmax(y))
        top_conf = float(y[top_i]) if top_i < y.size else 0.0
        pred = LABELS[top_i] if top_i < len(LABELS) else "unknown"
        if top_conf < THRESH_UNKNOWN:
            pred = "unknown"

        return pred, top_conf, y

    # ---------- Main update loop ----------
    def _update_loop(self):
        # 1)  ESP queue
        try:
            while True:
                line = self.esp_queue.get_nowait()
                self._append_log("ESP: " + line)
                self.var_esp.set("ESP: " + self.esp_status)

                cm = parse_us_cm(line)
                if cm is not None:
                    self.last_us_cm = cm
                    self.var_us.set(f"US: {cm:.1f} cm")

                if is_esp_waiting_for_class(line, stop_cm=ESP_STOP_DISTANCE_CM):
                    self.waiting_for_class = True
                    if self.mode.get() == "manual":
                        self.var_state.set("State: ESP in asteptare (MANUAL) -> apasati un buton")
                    else:
                        self.var_state.set("State: ESP in asteptare (AUTO) -> citeste si trimite")
        except queue.Empty:
            pass

        # 2) Camera frame
        ok, frame = self.cap.read()
        if ok:
            x, y, w, h = ROI
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

            overlay = f"Mod={self.mode.get()} | Pornit={self.started} | Asteptare={self.waiting_for_class} | Pred={self.last_prediction}"
            cv2.putText(frame, overlay, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            # 3) AUTO mode: daca se asteapta achizitie+ trimitere
            now = time.time()
            if self.started and self.mode.get() == "auto" and self.waiting_for_class and (now - self.last_send_ts) >= SEND_COOLDOWN_S:
                self.waiting_for_class = False
                self.last_send_ts = now
                self.var_state.set("Stare: achizitie + trimitere")

                try:
                    pred, conf, yvec = self._run_model(frame)
                    self.last_prediction = pred
                    self.last_conf = conf
                    self.var_pred.set(f"Prediction: {pred}")
                    self.var_conf.set(f"Confidence: {conf:.2f}")

                    vec = ", ".join([f"{LABELS[i]}={float(yvec[i]):.2f}" for i in range(min(len(LABELS), yvec.size))])
                    self._append_log(f"[PY] Pred: {pred} ({conf:.2f}) | {vec}")

                    self._send_class(pred)
                    self.var_state.set("Stare: trimis clasa (AUTO), asteptare urmatorul obiect")
                except Exception as e:
                    self._append_log(f"[PY] eroare de trimite: {e}")
                    self.var_state.set("State: eroare de primire")

        if self.running:
            self.root.after(15, self._update_loop)

    def on_close(self):
        self.running = False
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    root.geometry("1150x680")
    SorterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
