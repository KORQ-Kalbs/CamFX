# pip install customtkinter opencv-python Pillow numpy pyinstaller
# pyinstaller --onefile --windowed --name CamFX_Studio camfx_studio.py

import logging
import queue
import threading

import cv2
import numpy as np
from PIL import Image, ImageTk

import customtkinter as ctk

logging.basicConfig(level=logging.INFO)


class EffectProcessor:
    """Pure NumPy effect math with no UI dependencies."""

    def apply(self, arr, effect, intensity, param_a, param_b):
        if effect == "Color Tint":
            return self._effect_color_tint(arr, intensity, param_a, param_b)
        if effect == "Contrast Curve":
            return self._effect_contrast_curve(arr, intensity, param_a, param_b)
        if effect == "Pixel Mosaic":
            return self._effect_mosaic(arr, intensity, param_a, param_b)
        return arr

    def _effect_color_tint(self, arr, intensity, param_a, param_b):
        # -- SWAP POINT: --------------------------------------------------------
        # Replace the numpy ops below with your own math.
        # Contract:
        #   arr      : np.ndarray, shape (H, W, 3), dtype float32, range [0, 255]
        #   intensity: float, range [0.0, 1.0]
        #   param_a  : float, range [0.0, 1.0]
        #   param_b  : float, range [0.0, 1.0]
        #   returns  : np.ndarray same shape/dtype -- do NOT clip here, caller clips
        # -----------------------------------------------------------------------
        out = arr.copy()
        warmth = 0.6 + (param_a * 0.8)
        cool = 0.6 + (param_b * 0.8)
        r_scale = 1.0 + (intensity * warmth * 0.6)
        g_scale = 1.0 + (intensity * (1.2 - warmth) * 0.3)
        b_scale = 1.0 + (intensity * cool * 0.6)
        out[..., 0] *= r_scale
        out[..., 1] *= g_scale
        out[..., 2] *= b_scale
        return out

    def _effect_contrast_curve(self, arr, intensity, param_a, param_b):
        # -- SWAP POINT: --------------------------------------------------------
        # Replace the numpy ops below with your own math.
        # Contract:
        #   arr      : np.ndarray, shape (H, W, 3), dtype float32, range [0, 255]
        #   intensity: float, range [0.0, 1.0]
        #   param_a  : float, range [0.0, 1.0]
        #   param_b  : float, range [0.0, 1.0]
        #   returns  : np.ndarray same shape/dtype -- do NOT clip here, caller clips
        # -----------------------------------------------------------------------
        gamma = 0.4 + (2.6 * param_a)
        lifted = arr + ((param_b - 0.5) * 20.0)
        curve = 255.0 * np.power(np.clip(lifted, 0.0, 255.0) / 255.0, gamma)
        return (arr * (1.0 - intensity)) + (curve * intensity)

    def _effect_mosaic(self, arr, intensity, param_a, param_b):
        # -- SWAP POINT: --------------------------------------------------------
        # Replace the numpy ops below with your own math.
        # Contract:
        #   arr      : np.ndarray, shape (H, W, 3), dtype float32, range [0, 255]
        #   intensity: float, range [0.0, 1.0]
        #   param_a  : float, range [0.0, 1.0]
        #   param_b  : float, range [0.0, 1.0]
        #   returns  : np.ndarray same shape/dtype -- do NOT clip here, caller clips
        # -----------------------------------------------------------------------
        block = max(2, int(4 + (param_b * 32)))
        height, width = arr.shape[:2]
        grid_h = height // block
        grid_w = width // block
        if grid_h == 0 or grid_w == 0:
            return arr
        trimmed = arr[: grid_h * block, : grid_w * block]
        reduced = trimmed.reshape(grid_h, block, grid_w, block, 3).mean(axis=(1, 3))
        expanded = np.repeat(np.repeat(reduced, block, axis=0), block, axis=1)
        mosaic = arr.copy()
        mosaic[: grid_h * block, : grid_w * block] = expanded
        blend = intensity * (0.3 + (0.7 * param_a))
        return (arr * (1.0 - blend)) + (mosaic * blend)


class CaptureThread(threading.Thread):
    """Webcam read loop that feeds frames into a queue."""

    def __init__(self, cap, frame_queue):
        super().__init__(daemon=True)
        self.cap = cap
        self.frame_queue = frame_queue
        self.running = True

    def run(self):
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                try:
                    self.frame_queue.put_nowait(frame)
                except queue.Full:
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.frame_queue.put_nowait(frame)
                    except queue.Full:
                        pass
        except Exception:
            logging.exception("CaptureThread failed")

    def stop(self):
        self.running = False


class ProcessingThread(threading.Thread):
    """One-shot background processor for static image effects."""

    def __init__(
        self,
        image,
        processor,
        effect,
        intensity,
        param_a,
        param_b,
        output_queue,
    ):
        super().__init__(daemon=True)
        self.image = image
        self.processor = processor
        self.effect = effect
        self.intensity = intensity
        self.param_a = param_a
        self.param_b = param_b
        self.output_queue = output_queue

    def run(self):
        try:
            arr = np.array(self.image).astype(np.float32)
            out = self.processor.apply(
                arr,
                self.effect,
                self.intensity,
                self.param_a,
                self.param_b,
            )
            out = np.clip(out, 0, 255).astype(np.uint8)
            self.output_queue.put(Image.fromarray(out))
        except Exception:
            logging.exception("ProcessingThread failed")


class CTkMessagebox(ctk.CTkToplevel):
    """Minimal message box replacement to avoid extra dependencies."""

    def __init__(self, title="Error", message=""):
        super().__init__()
        self.title(title)
        self.geometry("360x160")
        self.resizable(False, False)
        self.grab_set()
        label = ctk.CTkLabel(self, text=message, wraplength=320, justify="left")
        label.pack(padx=20, pady=(20, 10), anchor="w")
        button = ctk.CTkButton(self, text="OK", command=self._close)
        button.pack(pady=(0, 20))
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _close(self):
        self.grab_release()
        self.destroy()


class CamFXApp(ctk.CTk):
    """Main application window and UI wiring."""

    PREVIEW_SIZE = (780, 660)

    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("System")
        self.title("CamFX Studio")
        self.geometry("1100x700")
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.processor = EffectProcessor()
        self.effects = {
            "Color Tint": {
                "labels": ("Intensity", "Tint A", "Tint B"),
                "skip": 1,
            },
            "Contrast Curve": {
                "labels": ("Intensity", "Gamma", "Lift"),
                "skip": 1,
            },
            "Pixel Mosaic": {
                "labels": ("Intensity", "Detail", "Block Size"),
                "skip": 3,
            },
        }

        self.frame_queue = queue.Queue(maxsize=2)
        self.process_queue = queue.Queue(maxsize=1)
        self.capture_thread = None
        self.cap = None
        self.camera_active = False
        self._processing = False
        self._frame_counter = 0
        self._last_processed_pil = None
        self._current_full_pil = None
        self._image_pil = None

        self._build_layout()
        self._poll_frame()

    def _build_layout(self):
        self.grid_columnconfigure(0, minsize=300)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.left_panel = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.left_panel.grid(row=0, column=0, sticky="nsw")

        self.right_panel = ctk.CTkFrame(self, corner_radius=0)
        self.right_panel.grid(row=0, column=1, sticky="nsew")
        self.right_panel.grid_rowconfigure(0, weight=1)
        self.right_panel.grid_columnconfigure(0, weight=1)

        self.source_var = ctk.StringVar(value="Camera")
        self.source_selector = ctk.CTkSegmentedButton(
            self.left_panel,
            values=["Camera", "Image"],
            variable=self.source_var,
            command=self._on_source_change,
        )
        self.source_selector.pack(padx=20, pady=(20, 10), fill="x")

        self.toggle_button = ctk.CTkButton(
            self.left_panel,
            text="Toggle Camera",
            command=self._toggle_camera,
        )
        self.toggle_button.pack(padx=20, pady=(0, 10), fill="x")

        self.upload_button = ctk.CTkButton(
            self.left_panel,
            text="Upload Image",
            command=self._upload_image,
        )
        self.upload_button.pack(padx=20, pady=(0, 20), fill="x")

        separator = ctk.CTkFrame(self.left_panel, height=2)
        separator.pack(padx=20, pady=(0, 15), fill="x")

        effect_title = ctk.CTkLabel(self.left_panel, text="EFFECT")
        effect_title.pack(padx=20, pady=(0, 10), anchor="w")

        self.effect_var = ctk.StringVar(value="Color Tint")
        self.effect_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=list(self.effects.keys()),
            variable=self.effect_var,
            command=self._on_effect_change,
        )
        self.effect_menu.pack(padx=20, pady=(0, 15), fill="x")

        slider_panel = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        slider_panel.pack(padx=20, pady=(0, 10), fill="x")

        self.intensity_label, self.intensity_slider, self.intensity_value = (
            self._add_slider_row(slider_panel, 0, "Intensity")
        )
        self.param_a_label, self.param_a_slider, self.param_a_value = (
            self._add_slider_row(slider_panel, 1, "Param A")
        )
        self.param_b_label, self.param_b_slider, self.param_b_value = (
            self._add_slider_row(slider_panel, 2, "Param B")
        )

        self.apply_button = ctk.CTkButton(
            self.left_panel,
            text="Apply Effect",
            command=self._apply_effect,
        )
        self.apply_button.pack(padx=20, pady=(10, 10), fill="x")

        self.save_button = ctk.CTkButton(
            self.left_panel,
            text="Save Frame",
            command=self._save_frame,
        )
        self.save_button.pack(padx=20, pady=(0, 10), fill="x")

        self.status_label = ctk.CTkLabel(self.left_panel, text="Ready")
        self.status_label.pack(padx=20, pady=(10, 20), anchor="w")

        self.preview_label = ctk.CTkLabel(
            self.right_panel,
            text="No input",
            width=self.PREVIEW_SIZE[0],
            height=self.PREVIEW_SIZE[1],
            anchor="center",
        )
        self.preview_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        self._update_slider_labels()
        self._update_slider_values()

    def _add_slider_row(self, parent, row, label_text):
        row_frame = ctk.CTkFrame(parent, fg_color="transparent")
        row_frame.grid(row=row, column=0, sticky="ew", pady=5)
        row_frame.grid_columnconfigure(1, weight=1)

        label = ctk.CTkLabel(row_frame, text=label_text, width=80, anchor="w")
        label.grid(row=0, column=0, sticky="w")

        slider = ctk.CTkSlider(
            row_frame,
            from_=0.0,
            to=1.0,
            command=self._on_slider_change,
        )
        slider.set(0.5)
        slider.grid(row=0, column=1, padx=(10, 10), sticky="ew")

        value = ctk.CTkLabel(
            row_frame,
            text="0.50",
            width=50,
            anchor="e",
            font=("Consolas", 12),
        )
        value.grid(row=0, column=2, sticky="e")

        return label, slider, value

    def _set_status(self, text):
        self.status_label.configure(text=text)

    def _show_error(self, message):
        CTkMessagebox(title="Error", message=message)

    def _on_source_change(self, value):
        if value == "Image":
            self._stop_camera()
            self.toggle_button.configure(state="disabled")
            if self._image_pil is None:
                self._set_status("Image mode: no image loaded")
            else:
                self._display_image(self._image_pil)
            return

        self.toggle_button.configure(state="normal")
        self._set_status("Camera mode: toggle to start")

    def _on_effect_change(self, _value):
        self._update_slider_labels()

    def _on_slider_change(self, _value):
        self._update_slider_values()

    def _update_slider_labels(self):
        labels = self.effects[self.effect_var.get()]["labels"]
        self.intensity_label.configure(text=labels[0])
        self.param_a_label.configure(text=labels[1])
        self.param_b_label.configure(text=labels[2])

    def _update_slider_values(self):
        self.intensity_value.configure(text=f"{self.intensity_slider.get():.2f}")
        self.param_a_value.configure(text=f"{self.param_a_slider.get():.2f}")
        self.param_b_value.configure(text=f"{self.param_b_slider.get():.2f}")

    def _toggle_camera(self):
        if self.source_var.get() != "Camera":
            self.source_var.set("Camera")
            self._on_source_change("Camera")

        if self.camera_active:
            self._stop_camera()
            self._set_status("Camera stopped")
            return

        self._start_camera()

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self._set_status("Camera not found")
            self.toggle_button.configure(state="disabled")
            self._show_error("Camera not found. Please connect a webcam.")
            return

        self.capture_thread = CaptureThread(self.cap, self.frame_queue)
        self.capture_thread.start()
        self.camera_active = True
        self._frame_counter = 0
        self._set_status("Camera running")

    def _stop_camera(self):
        if self.capture_thread:
            self.capture_thread.stop()
            self.capture_thread = None
        if self.cap:
            self.cap.release()
            self.cap = None
        self.camera_active = False

    def _upload_image(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")],
        )
        if not path:
            return
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            logging.exception("Failed to open image")
            self._show_error("Unsupported image file.")
            return

        self._image_pil = image
        self._current_full_pil = image
        self.source_var.set("Image")
        self._on_source_change("Image")
        self._display_image(image)
        self._set_status("Image loaded")

    def _poll_frame(self):
        if self.source_var.get() == "Camera" and self.camera_active:
            try:
                frame = self.frame_queue.get_nowait()
            except queue.Empty:
                frame = None

            if frame is not None:
                self._frame_counter += 1
                effect_name = self.effect_var.get()
                effect_skip = self.effects[effect_name]["skip"]
                apply_now = (self._frame_counter % effect_skip) == 0

                if apply_now:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil = Image.fromarray(rgb)
                    processed = self._apply_effect_to_image(pil)
                    self._last_processed_pil = processed
                    self._display_image(processed)
                elif self._last_processed_pil is not None:
                    self._display_image(self._last_processed_pil)
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self._display_image(Image.fromarray(rgb))

        if self.source_var.get() == "Image":
            try:
                processed = self.process_queue.get_nowait()
            except queue.Empty:
                processed = None
            if processed is not None:
                self._processing = False
                self._current_full_pil = processed
                self._display_image(processed)
                self._set_status("Effect applied")

        self.after(16, self._poll_frame)

    def _apply_effect(self):
        if self.source_var.get() != "Image":
            self._set_status("Live mode applies effects automatically")
            return

        if self._image_pil is None:
            self._show_error("No image loaded.")
            return

        if self._processing:
            self._set_status("Processing...")
            return

        effect = self.effect_var.get()
        intensity = float(self.intensity_slider.get())
        param_a = float(self.param_a_slider.get())
        param_b = float(self.param_b_slider.get())
        image_copy = self._image_pil.copy()
        self._processing = True
        self._set_status("Processing...")

        thread = ProcessingThread(
            image_copy,
            self.processor,
            effect,
            intensity,
            param_a,
            param_b,
            self.process_queue,
        )
        thread.start()

    def _apply_effect_to_image(self, pil_image):
        arr = np.array(pil_image).astype(np.float32)
        effect = self.effect_var.get()
        intensity = float(self.intensity_slider.get())
        param_a = float(self.param_a_slider.get())
        param_b = float(self.param_b_slider.get())
        out = self.processor.apply(arr, effect, intensity, param_a, param_b)
        out = np.clip(out, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    def _display_image(self, pil_image):
        self._current_full_pil = pil_image
        fitted = self._fit_image(pil_image, self.PREVIEW_SIZE)
        self._tk_image = ImageTk.PhotoImage(fitted)
        self.preview_label.configure(image=self._tk_image, text="")

    def _fit_image(self, image, target_size):
        target_w, target_h = target_size
        src_w, src_h = image.size
        if src_w == 0 or src_h == 0:
            return image
        scale = min(target_w / src_w, target_h / src_h)
        new_size = (max(1, int(src_w * scale)), max(1, int(src_h * scale)))
        return image.resize(new_size, Image.LANCZOS)

    def _save_frame(self):
        if self._current_full_pil is None:
            self._show_error("No frame to save.")
            return

        from tkinter import filedialog

        path = filedialog.asksaveasfilename(
            title="Save Frame",
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if not path:
            return
        try:
            self._current_full_pil.save(path, format="PNG")
            self._set_status("Saved frame")
        except OSError:
            logging.exception("Failed to save image")
            self._show_error("Save failed. Check permissions or disk space.")

    def _on_close(self):
        self._stop_camera()
        self.destroy()


if __name__ == "__main__":
    app = CamFXApp()
    app.mainloop()
