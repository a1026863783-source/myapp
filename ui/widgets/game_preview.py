
"""
Game Preview Widget for displaying real-time capture and overlays.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, Any, Optional

from PyQt5.QtCore import Qt, pyqtSlot
from PyQt5.QtGui import QImage, QPainter, QPen, QColor, QFont
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QCheckBox, QHBoxLayout, QSizePolicy

try:
    from PIL import Image
except ImportError:
    Image = None


class GamePreview(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.logger = logging.getLogger(__name__)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._controls_height = 32
        
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(4)
        
        # Canvas
        self.canvas = PreviewCanvas(self)
        self.layout.addWidget(self.canvas)
        
        # Controls
        self.controls_layout = QHBoxLayout()
        self.cb_show_regions = QCheckBox("显示识别区域")
        self.cb_show_regions.setChecked(True)
        self.cb_show_regions.stateChanged.connect(self.canvas.set_show_regions)
        
        self.controls_layout.addWidget(self.cb_show_regions)
        self.controls_layout.addStretch()
        
        self.layout.addLayout(self.controls_layout)
        self.set_target_canvas_size(320, 180)

    def update_frame(self, image: Image.Image, data: Dict[str, Any]):
        self.canvas.update_frame(image, data)

    def set_target_canvas_size(self, width: int, height: int) -> None:
        """Set fixed 16:9-like preview board size."""
        w = max(int(width), 240)
        h = max(int(height), 135)
        self.canvas.setFixedSize(w, h)
        self.setFixedSize(w, h + self._controls_height)


class PreviewCanvas(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 135)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #121212; border: 1px solid #2e2e32; border-radius: 6px;")
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        
        self.current_image: Optional[QImage] = None
        self.recognition_data: Dict[str, Any] = {}
        self.show_regions = True
        self._last_render_ts: float = 0.0
        self._min_render_interval: float = 0.03

    @pyqtSlot(int)
    def set_show_regions(self, state: int):
        self.show_regions = bool(state)
        self.update()

    def update_frame(self, pil_image: Image.Image, data: Dict[str, Any]):
        if Image is None:
            return
        if not pil_image:
            return
        now = time.perf_counter()
        # Drop intermediate frames when UI thread is under pressure.
        if (now - self._last_render_ts) < self._min_render_interval:
            return
        self._last_render_ts = now

        try:
            # Keep conversion lightweight to reduce preview lag.
            rgb = pil_image.convert("RGB")
            im_data = rgb.tobytes("raw", "RGB")
            qim = QImage(
                im_data,
                rgb.width,
                rgb.height,
                rgb.width * 3,
                QImage.Format_RGB888,
            )
            self.current_image = qim.copy()  # detach from raw buffer
            self.recognition_data = data
            self.update()  # Trigger paintEvent
        except Exception as e:
            print(f"Preview Error: {e}")

    def mousePressEvent(self, event):
        pass

    def mouseMoveEvent(self, event):
        pass

    def mouseReleaseEvent(self, event):
        pass

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self.contentsRect()

        if self.current_image:
            scaled_img = self.current_image.scaled(
                rect.size(),
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
            x = (rect.width() - scaled_img.width()) // 2
            y = (rect.height() - scaled_img.height()) // 2
            painter.drawImage(x, y, scaled_img)

            if self.show_regions:
                self._draw_overlays(
                    painter, x, y,
                    scaled_img.width(), scaled_img.height(),
                    self.current_image.width(), self.current_image.height(),
                )
        else:
            painter.setPen(QPen(Qt.white))
            painter.drawText(rect, Qt.AlignCenter, "等待画面...")

    def _draw_overlays(
        self, painter: QPainter,
        offset_x: int, offset_y: int,
        draw_w: int, draw_h: int,
        orig_w: int, orig_h: int,
    ):
        if not self.recognition_data:
            return

        pen = QPen(QColor(0, 255, 0, 200))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))

        buttons = self.recognition_data.get("buttons", [])
        if buttons:
            text = f"识别按钮: {buttons}"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(text) + 12
            th = fm.height() + 6
            painter.setPen(QPen(Qt.NoPen))
            painter.setBrush(QColor(0, 0, 0, 160))
            painter.drawRoundedRect(offset_x + 6, offset_y + 6, tw, th, 4, 4)
            painter.setPen(pen)
            painter.drawText(offset_x + 12, offset_y + 6 + fm.ascent() + 3, text)

        hand = self.recognition_data.get("hand_cards", [])
        if hand:
            text = f"手牌: {len(hand)}张"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(text) + 12
            th = fm.height() + 6
            painter.setPen(QPen(Qt.NoPen))
            painter.setBrush(QColor(0, 0, 0, 160))
            painter.drawRoundedRect(offset_x + 6, offset_y + 28, tw, th, 4, 4)
            painter.setPen(pen)
            painter.drawText(offset_x + 12, offset_y + 28 + fm.ascent() + 3, text)

        bottom = self.recognition_data.get("landlord_bottom_cards", [])
        if bottom:
            # Draw bottom cards at the top center
            text = f"底牌: {bottom}"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(text) + 12
            th = fm.height() + 6
            # Centered at top
            draw_x = offset_x + (draw_w - tw) // 2
            draw_y = offset_y + 10
            
            painter.setPen(QPen(Qt.NoPen))
            painter.setBrush(QColor(0, 0, 0, 160))
            painter.drawRoundedRect(draw_x, draw_y, tw, th, 4, 4)
            painter.setPen(QPen(QColor(255, 215, 0, 220))) # Gold color for bottom cards
            painter.drawText(draw_x + 6, draw_y + fm.ascent() + 3, text)

