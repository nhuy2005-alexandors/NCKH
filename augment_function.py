import numpy as np
import random
import math

# --- IMPORT CHUẨN ---
import mediapipe as mp

mp_holistic = mp.solutions.holistic
# --------------------

N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21
N_TOTAL_LANDMARKS = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS + N_HAND_LANDMARKS

ALL_POSE_CONNECTIONS = list(mp_holistic.POSE_CONNECTIONS)
UPPER_BODY_POSE_CONNECTIONS = []
for connection in ALL_POSE_CONNECTIONS:
    if connection[0] < N_UPPER_BODY_POSE_LANDMARKS and connection[1] < N_UPPER_BODY_POSE_LANDMARKS:
        UPPER_BODY_POSE_CONNECTIONS.append(connection)


# --- HÀM 1: SCALE ---
def scale_keypoints_sequence(keypoints_sequence, scale_factor_range=(0.7, 1.26), num_total_landmarks=N_TOTAL_LANDMARKS,
                             num_pose_landmarks_for_center=N_UPPER_BODY_POSE_LANDMARKS - 2, normalize_to_01=True):
    processed_sequence = []
    if not keypoints_sequence: return processed_sequence

    current_scale_factor = random.uniform(scale_factor_range[0], scale_factor_range[1])

    if current_scale_factor <= 0:
        return [kp.copy() if isinstance(kp, np.ndarray) else kp for kp in keypoints_sequence]

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None: processed_sequence.append(None); continue
        try:
            current_points_3d = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
        except ValueError:
            processed_sequence.append(frame_keypoints_flat.copy()); continue

        pose_points = current_points_3d[0:N_UPPER_BODY_POSE_LANDMARKS]
        other_points = current_points_3d[N_UPPER_BODY_POSE_LANDMARKS:]
        points_center_list = [pose_points[0:num_pose_landmarks_for_center]]
        if other_points.shape[0] > 0: points_center_list.append(other_points)

        center_x, center_y = 0.0, 0.0
        can_calculate_center = False
        points_concat = np.concatenate(points_center_list, axis=0)
        valid_mask = np.any(points_concat != 0, axis=1)
        valid_points = points_concat[valid_mask]

        if valid_points.shape[0] > 0:
            center_x, center_y = np.median(valid_points[:, 0]), np.median(valid_points[:, 1])
            can_calculate_center = True
        else:
            all_valid = current_points_3d[np.any(current_points_3d != 0, axis=1)]
            if all_valid.shape[0] > 0:
                center_x, center_y = np.median(all_valid[:, 0]), np.median(all_valid[:, 1])
                can_calculate_center = True

        if can_calculate_center:
            mask_s = np.any(current_points_3d != 0, axis=1)
            if np.any(mask_s):
                current_points_3d[mask_s, 0] = (current_points_3d[
                                                    mask_s, 0] - center_x) * current_scale_factor + center_x
                current_points_3d[mask_s, 1] = (current_points_3d[
                                                    mask_s, 1] - center_y) * current_scale_factor + center_y

        if normalize_to_01:
            mask_n = np.any(current_points_3d[:, :2] != 0, axis=1)
            if np.any(mask_n):
                xc, yc = current_points_3d[mask_n, 0], current_points_3d[mask_n, 1]
                min_x, max_x, min_y, max_y = np.min(xc), np.max(xc), np.min(yc), np.max(yc)
                if (max_x - min_x) > 1e-7:
                    current_points_3d[mask_n, 0] = (xc - min_x) / (max_x - min_x)
                elif xc.size > 0:
                    current_points_3d[mask_n, 0] = 0.5
                if (max_y - min_y) > 1e-7:
                    current_points_3d[mask_n, 1] = (yc - min_y) / (max_y - min_y)
                elif yc.size > 0:
                    current_points_3d[mask_n, 1] = 0.5

        processed_sequence.append(current_points_3d.flatten())
    return processed_sequence


# --- HÀM 2: ROTATE ---
def rotate_keypoints_sequence(keypoints_sequence, angle_degrees_range=(-15.0, 15.0),
                              num_total_landmarks=N_TOTAL_LANDMARKS,
                              num_pose_landmarks_for_center=N_UPPER_BODY_POSE_LANDMARKS - 2):
    rotated_sequence = []
    if not keypoints_sequence: return rotated_sequence

    angle_rad = math.radians(random.uniform(angle_degrees_range[0], angle_degrees_range[1]))
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    for frame_flat in keypoints_sequence:
        if frame_flat is None: rotated_sequence.append(None); continue
        try:
            points = frame_flat.copy().reshape(num_total_landmarks, 3)
        except:
            rotated_sequence.append(frame_flat.copy()); continue

        pose_p = points[0:N_UPPER_BODY_POSE_LANDMARKS]
        other_p = points[N_UPPER_BODY_POSE_LANDMARKS:]
        center_pts = np.concatenate([pose_p[0:num_pose_landmarks_for_center], other_p], axis=0)
        valid = center_pts[np.any(center_pts != 0, axis=1)]

        cx, cy = 0.0, 0.0
        if valid.shape[0] > 0:
            cx, cy = np.median(valid[:, 0]), np.median(valid[:, 1])
        else:
            all_v = points[np.any(points != 0, axis=1)]
            if all_v.shape[0] > 0:
                cx, cy = np.median(all_v[:, 0]), np.median(all_v[:, 1])
            else:
                rotated_sequence.append(frame_flat.copy()); continue

        mask = np.any(points != 0, axis=1)
        x, y = points[mask, 0], points[mask, 1]
        xt, yt = x - cx, y - cy
        points[mask, 0] = xt * cos_a - yt * sin_a + cx
        points[mask, 1] = xt * sin_a + yt * cos_a + cy
        rotated_sequence.append(points.flatten())
    return rotated_sequence


# --- HÀM 3: TRANSLATE ---
def translate_keypoints_sequence(keypoints_sequence, translate_x_range=(-0.05, 0.05), translate_y_range=(-0.05, 0.05),
                                 clip_to_01=True, num_total_landmarks=N_TOTAL_LANDMARKS):
    translated_sequence = []
    if not keypoints_sequence: return translated_sequence

    dx = random.uniform(translate_x_range[0], translate_x_range[1])
    dy = random.uniform(translate_y_range[0], translate_y_range[1])

    for frame_flat in keypoints_sequence:
        if frame_flat is None: translated_sequence.append(None); continue
        try:
            points = frame_flat.copy().reshape(num_total_landmarks, 3)
        except:
            translated_sequence.append(frame_flat.copy()); continue

        mask = np.any(points != 0, axis=1)
        points[mask, 0] += dx
        points[mask, 1] += dy
        if clip_to_01:
            points[mask, 0] = np.clip(points[mask, 0], 0.0, 1.0)
            points[mask, 1] = np.clip(points[mask, 1], 0.0, 1.0)
        translated_sequence.append(points.flatten())
    return translated_sequence


# --- HÀM 4: TIME STRETCH ---
def time_stretch_keypoints_sequence(keypoints_sequence, speed_factor_range=(0.8, 1.2)):
    if not keypoints_sequence: return keypoints_sequence
    valid = [kp for kp in keypoints_sequence if kp is not None]
    if not valid: return keypoints_sequence

    speed = random.uniform(speed_factor_range[0], speed_factor_range[1])
    if speed <= 0: return keypoints_sequence

    num_orig = len(valid)
    num_new = int(round(num_orig / speed))
    if num_new == 0: return [valid[0]]

    indices = np.clip(np.round(np.linspace(0, num_orig - 1, num_new)).astype(int), 0, num_orig - 1)
    return [valid[i].copy() for i in indices]


# --- HÀM 5: INTER HAND DISTANCE (IK) ---
POSE_LM_LEFT_SHOULDER, POSE_LM_RIGHT_SHOULDER = 11, 12
POSE_LM_LEFT_ELBOW, POSE_LM_RIGHT_ELBOW = 13, 14
POSE_LM_LEFT_WRIST, POSE_LM_RIGHT_WRIST = 15, 16


def solve_2_link_ik_2d_v2(p_s, p_w_t, l1, l2, orig_e=None, orig_w=None, prefer_orig=True):
    d = np.linalg.norm(p_w_t - p_s)
    l1, l2 = max(1e-5, l1), max(1e-5, l2)
    if d > l1 + l2 - 1e-5: return p_s + (p_w_t - p_s) / d * l1
    if d < abs(l1 - l2) + 1e-5: return orig_e.copy() if orig_e is not None else p_s
    if d < 1e-9: d = 1e-9

    a = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(max(0, l1 ** 2 - a ** 2))
    p2 = p_s + a * (p_w_t - p_s) / d
    perp = np.array([-(p_w_t[1] - p_s[1]), (p_w_t[0] - p_s[0])]) / d

    sol1 = p2 + h * perp
    sol2 = p2 - h * perp
    if not prefer_orig or orig_e is None: return sol1
    return sol1 if np.linalg.norm(sol1 - orig_e) <= np.linalg.norm(sol2 - orig_e) else sol2


def inter_hand_distance(keypoints_sequence, total_dx_range=(-0.1, 0.1), dy_range=(-0.03, 0.03), clip=True,
                        num_total=N_TOTAL_LANDMARKS):
    res = []
    if not keypoints_sequence: return res
    dx_c = random.uniform(total_dx_range[0], total_dx_range[1])
    dy_s = random.uniform(dy_range[0], dy_range[1])

    for frame_flat in keypoints_sequence:
        if frame_flat is None: res.append(None); continue
        try:
            pts = frame_flat.copy().reshape(num_total, 3)
        except:
            res.append(frame_flat.copy()); continue

        sl, el, wl = pts[11, 0:2], pts[13, 0:2], pts[15, 0:2]
        sr, er, wr = pts[12, 0:2], pts[14, 0:2], pts[16, 0:2]
        val_l = np.all(sl != 0) and np.all(el != 0) and np.all(wl != 0)
        val_r = np.all(sr != 0) and np.all(er != 0) and np.all(wr != 0)

        wl_tx, wr_tx = wl[0], wr[0]
        if np.all(wl != 0) and np.all(wr != 0):
            mid = (wl[0] + wr[0]) / 2
            dist = abs(wr[0] - wl[0])
            t_dist = max(0.01, dist + dx_c)
            if wl[0] <= wr[0]:
                wl_tx, wr_tx = mid - t_dist / 2, mid + t_dist / 2
            else:
                wr_tx, wl_tx = mid - t_dist / 2, mid + t_dist / 2

        if val_l:
            pts[13, 0:2] = solve_2_link_ik_2d_v2(sl, np.array([wl_tx, wl[1]]), np.linalg.norm(el - sl),
                                                 np.linalg.norm(wl - el), el, wl)
            dx = wl_tx - wl[0]
            idx_h = range(N_UPPER_BODY_POSE_LANDMARKS, N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS)
            mask_h = np.any(pts[idx_h] != 0, axis=1)
            pts[idx_h][mask_h, 0] += dx
            pts[15, 0] = wl_tx

        if val_r:
            pts[14, 0:2] = solve_2_link_ik_2d_v2(sr, np.array([wr_tx, wr[1]]), np.linalg.norm(er - sr),
                                                 np.linalg.norm(wr - er), er, wr)
            dx = wr_tx - wr[0]
            idx_h = range(N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS, num_total)
            mask_h = np.any(pts[idx_h] != 0, axis=1)
            pts[idx_h][mask_h, 0] += dx
            pts[16, 0] = wr_tx

        if abs(dy_s) > 1e-5:
            for i in [13, 14, 15, 16] + list(range(25, num_total)):
                if np.any(pts[i, 0:2] != 0): pts[i, 1] += dy_s

        if clip:
            mask = np.any(pts[:, 0:2] != 0, axis=1)
            mask[0:11] = False
            pts[mask, 0] = np.clip(pts[mask, 0], 0, 1)
            pts[mask, 1] = np.clip(pts[mask, 1], 0, 1)
        res.append(pts.flatten())
    return res