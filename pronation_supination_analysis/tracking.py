from typing import List, Tuple
import numpy as np
import cv2
from .utils_logging import clamp

def extract_templates(img: np.ndarray, 
                      centers: List[Tuple[int, int]], 
                      tpl_size: int = 41) -> List[np.ndarray]:
    """
    Вырезает квадратные шаблоны фиксированного размера вокруг заданных центров на изображении
    (при выходе за границы — окно обрезается; если получилось пусто — возвращается нулевой шаблон).

    Args:
       - img - np.ndarray - исходный кадр изображения (BGR или градации серого), форма H×W×C или H×W
       - centers - List[Tuple[int,int]] - список центров шаблонов в пикселях [(cx, cy), ...]
       - tpl_size - int - размер сторон квадратного шаблона, пикс (нечётное число предпочтительно)

    Returns:
       - templates - List[np.ndarray] - список вырезанных шаблонов; каждый элемент имеет форму
         примерно tpl_size×tpl_size×C (или меньше у границы кадра); если окно пустое, шаблон заполняется нулями

    Exception:
      - TypeError - когда входные аргументы неподходящего типа (например, centers не является списком пар ints)
      - ValueError - когда tpl_size <= 0
    """

    h, w = img.shape[:2]
    tpls = []
    r = tpl_size // 2
    for (cx, cy) in centers:
        x0, y0 = clamp(cx - r, 0, w - 1), clamp(cy - r, 0, h - 1)
        x1, y1 = clamp(cx + r, 1, w), clamp(cy + r, 1, h)
        tpl = img[y0:y1, x0:x1].copy()
        if tpl.size == 0:
            tpl = np.zeros((tpl_size, tpl_size, 3), dtype=np.uint8)
        tpls.append(tpl)
    return tpls

def track_points_template(prev_img: np.ndarray,
                          cur_img: np.ndarray,
                          prev_pts: List[Tuple[int, int]],
                          tpls: List[np.ndarray],
                          search_radius: int = 32) -> List[Tuple[int, int]]:
    """
    Обновляет координаты точек по шаблонному сопоставлению: вокруг прежнего положения каждой точки
    берётся окно поиска и в нём находится сдвиг шаблона (cv2.TM_CCOEFF_NORMED).

    Args:
       - prev_img - np.ndarray - предыдущий кадр (BGR или градации серого), форма H×W×C или H×W
       - cur_img - np.ndarray - текущий кадр в том же формате/типе, что и prev_img
       - prev_pts - List[Tuple[int,int]] - координаты точек на предыдущем кадре [(x, y), ...]
       - tpls - List[np.ndarray] - список шаблонов, соответствующих точкам prev_pts (один на точку)
       - search_radius - int - радиус окна поиска вокруг (x, y), пикс

    Returns:
       - points - List[Tuple[int,int]] - новые координаты центров на текущем кадре; если окно поиска
         меньше шаблона (на границе), возвращается прежняя точка без обновления

    Exception:
      - cv2.error - когда типы/каналы prev_img, cur_img и шаблонов несовместимы с matchTemplate
      - TypeError - при некорректных типах аргументов (например, списки координат не из пар ints)
      - ValueError - когда search_radius <= 0
    """

    h, w = cur_img.shape[:2]
    out_pts = []
    for (px, py), tpl in zip(prev_pts, tpls):
        r = search_radius
        x0, y0 = clamp(px - r, 0, w - 1), clamp(py - r, 0, h - 1)
        x1, y1 = clamp(px + r, 1, w), clamp(py + r, 1, h)
        roi = cur_img[y0:y1, x0:x1]
        method = cv2.TM_CCOEFF_NORMED
        if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
            out_pts.append((px, py))
            continue
        res = cv2.matchTemplate(roi, tpl, method)
        _, _, _, max_loc = cv2.minMaxLoc(res)
        dx, dy = max_loc
        cx = x0 + dx + tpl.shape[1] // 2
        cy = y0 + dy + tpl.shape[0] // 2
        out_pts.append((int(cx), int(cy)))
    return out_pts