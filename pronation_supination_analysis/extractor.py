from __future__ import annotations
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
import logging

from .ps_types import Point, FrameOutput
from .tracking import extract_templates, track_points_template
from .utils_logging import clamp
from .config import (
    MAX_HANDS, DET_CONF, TRK_CONF, SELECTED_NAMES, HAND_LANDMARK_NAMES,
    AUTO_INIT, INIT_LOOKAHEAD_FRAMES, AUTO_INIT_PROX_DIST, AUTO_INIT_LAT_OFFSET,
    FOREARM_POINTS, TPL_SIZE, SEARCH_RADIUS
)

try:
    import mediapipe as mp
except Exception:
    mp = None
    print("[WARN] mediapipe not available — install with `pip install mediapipe`.")

class InMemoryExtractor:
    def __init__(self) -> None:
        """
        Инициализирует MediaPipe Hands с заданными параметрами детекции/трекера кистей.

        Args:
            - без аргументов

        Returns:
            - None

        Exception:
            - RuntimeError - когда нарушены предусловия или входные данные некорректны

        """
        if mp is None:
            raise RuntimeError("mediapipe is required. Install with `pip install mediapipe`.")
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            min_detection_confidence=DET_CONF,
            min_tracking_confidence=TRK_CONF,
        )

    def _to_points(self, landmarks, w: int, h: int) -> Dict[str, Point]:
        """Преобразует лэндмарки MediaPipe в словарь точек с пиксельными и нормированными координатами,
        опционально добавляя глубину; оставляет только имена из SELECTED_NAMES.

        Args:
           - landmarks - Sequence[object] - последовательность объектов с атрибутами .x, .y, (.z)
           - w - int - ширина кадра в пикселях
           - h - int - высота кадра в пикселях

        Returns:
           - points - Dict[str, Point] - словарь {имя_точки -> Point(x,y,xn,yn,z,conf)} по выбранным лэндмаркам
        """

        pts: Dict[str, Point] = {}
        for idx, lm in enumerate(landmarks):
            name = HAND_LANDMARK_NAMES.get(idx, f"lm_{idx}")
            x = lm.x * w
            y = lm.y * h
            xn = float(lm.x)
            yn = float(lm.y)
            z = float(lm.z) if hasattr(lm, 'z') else None
            pts[name] = Point(x=x, y=y, xn=xn, yn=yn, z=z, conf=None)
        subset = {k: v for k, v in pts.items() if k in SELECTED_NAMES}
        return subset

    def _estimate_forearm_points(self, lms: Dict[str, Point], w: int, h: int,
                                 prox_dist: int = AUTO_INIT_PROX_DIST,
                                 lat_off: int = AUTO_INIT_LAT_OFFSET) -> Optional[List[Tuple[int,int]]]:
        """Оценивает координаты двух опорных точек предплечья (radial/ulnar) по запястью и MCP-суставам,
        ограничивая их границами кадра.

        Args:
           - lms - Dict[str, Point] - словарь лэндмарок кисти текущего кадра (должны быть 'wrist','index_mcp','pinky_mcp')
           - w - int - ширина кадра в пикселях
           - h - int - высота кадра в пикселях
           - prox_dist - int - смещение точки базы вдоль оси предплечья от запястья, пикс
           - lat_off - int - латеральное смещение от базы для разнесения радиальной/ульнарной точек, пикс

        Returns:
           - forearm_pts - Optional[List[Tuple[int,int]]] - список [(x_radial,y_radial),(x_ulnar,y_ulnar)] 
           - None, если оценка невозможна
        """

        need = ["wrist", "index_mcp", "pinky_mcp"]
        if not all(k in lms for k in need):
            return None
        wrist = np.array([lms["wrist"].x, lms["wrist"].y], dtype=float)
        idx_mcp = np.array([lms["index_mcp"].x, lms["index_mcp"].y], dtype=float)
        pnk_mcp = np.array([lms["pinky_mcp"].x, lms["pinky_mcp"].y], dtype=float)
        center = 0.5 * (idx_mcp + pnk_mcp)
        dir_f = wrist - center
        n = np.linalg.norm(dir_f)
        if n < 1e-6:
            return None
        dir_f /= n
        lat_axis = idx_mcp - pnk_mcp
        ln = np.linalg.norm(lat_axis)
        if ln < 1e-6:
            return None
        lat_axis /= ln
        base = wrist + dir_f * prox_dist
        radial = base + lat_axis * lat_off
        ulnar  = base - lat_axis * lat_off
        pts = [(int(clamp(radial[0], 0, w-1)), int(clamp(radial[1], 0, h-1))),
               (int(clamp(ulnar[0], 0, w-1)),  int(clamp(ulnar[1], 0, h-1)))]
        return pts

    def run(self, video_path: str) -> Dict[str, object]:
        """Выполняет полный цикл: открывает видео, авто-инициализирует опорные точки предплечья,
        извлекает лэндмарки кисти по кадрам и тречит предплечье шаблонами; возвращает структуру с метаданными и кадрами.

        Args:
           - video_path - str - путь к видеофайлу

        Returns:
           - result - Dict[str, object] - словарь с ключами:
             * meta: {fps, width, height, n_frames, video_path}
             * frames: список dict (asdict(FrameOutput)) для каждого кадра

        Exception:
          - RuntimeError - когда видео нельзя открыть / видео пустое / авто-инициализация 
           не нашла семена за первые (1+INIT_LOOKAHEAD_FRAMES) кадров
        """
        
        logger = logging.getLogger("ps.extractor")
        logger.info("open video: %s", video_path)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("cannot open video: %s", video_path)
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        ret, frame0 = cap.read()
        if not ret:
            logger.error("empty video: %s", video_path)
            raise RuntimeError("Empty video.")
        h, w = frame0.shape[:2]
        logger.debug("video fps=%.2f size=%dx%d", fps, w, h)

        # Авто-инициализация семян (без ручного фолбэка)
        seeds = None
        if AUTO_INIT:
            rgb0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2RGB)
            res0 = self.hands.process(rgb0)
            if res0.multi_hand_landmarks:
                hand0 = res0.multi_hand_landmarks[0]
                lms0 = self._to_points(hand0.landmark, w, h)
                seeds = self._estimate_forearm_points(lms0, w, h)
                if seeds is not None:
                    logger.info("auto-init seeds obtained on first frame")

            if seeds is None:
                logger.info("lookahead up to %d frames for auto-init", INIT_LOOKAHEAD_FRAMES)
                look_frame = frame0
                for i in range(INIT_LOOKAHEAD_FRAMES):
                    ret_l, look_frame = cap.read()
                    if not ret_l:
                        break
                    rgb = cv2.cvtColor(look_frame, cv2.COLOR_BGR2RGB)
                    res = self.hands.process(rgb)
                    if res.multi_hand_landmarks:
                        handL = res.multi_hand_landmarks[0]
                        lmsL = self._to_points(handL.landmark, w, h)
                        seeds = self._estimate_forearm_points(lmsL, w, h)
                        if seeds is not None:
                            logger.info("auto-init succeeded at lookahead frame %d", i + 1)
                            frame0 = look_frame
                            break

        if seeds is None:
            msg = f"Auto-init failed in first {1 + INIT_LOOKAHEAD_FRAMES} frames"
            logger.error(msg + " (manual initialization removed)")
            raise RuntimeError(msg)

        templates = extract_templates(frame0, seeds, tpl_size=TPL_SIZE)
        prev_pts = seeds
        prev_frame = frame0.copy()
        frames: List[FrameOutput] = []

        def process_one(frame, frame_index, cur_pts):
            time_ms = int(frame_index * 1000.0 / fps)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.hands.process(rgb)
            lms: Dict[str, Point] = {}
            if res.multi_hand_landmarks:
                hand = res.multi_hand_landmarks[0]
                lms = self._to_points(hand.landmark, w, h)
            forearm_dict: Dict[str, Point] = {}
            for name, (x, y) in zip(FOREARM_POINTS, cur_pts):
                forearm_dict[name] = Point(x=float(x), y=float(y), xn=x / w, yn=y / h,
                                           z=None, conf=None)
            frames.append(FrameOutput(frame_index, time_ms, lms, forearm_dict))

        # первый кадр
        process_one(frame0, 0, prev_pts)
        frame_index = 0

        # остальная последовательность
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1
            cur_pts = track_points_template(prev_frame, frame, prev_pts, templates,
                                            search_radius=SEARCH_RADIUS)
            prev_pts = cur_pts
            prev_frame = frame
            process_one(frame, frame_index, cur_pts)
            if frame_index % 100 == 0:
                logger.debug("processed %d frames…", frame_index)

        cap.release()
        logger.info("extracted frames: %d", len(frames))

        return {
            "meta": {"fps": fps, "width": w, "height": h, "n_frames": len(frames),
                     "video_path": str(video_path)},
            "frames": [asdict(f) for f in frames],
        }