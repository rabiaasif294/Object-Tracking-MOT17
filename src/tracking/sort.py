
import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou_batch(detections, trackers):
    if len(trackers) == 0:
        return np.zeros((len(detections), 0))

    xx1 = np.maximum(detections[:, None, 0], trackers[None, :, 0])
    yy1 = np.maximum(detections[:, None, 1], trackers[None, :, 1])
    xx2 = np.minimum(detections[:, None, 2], trackers[None, :, 2])
    yy2 = np.minimum(detections[:, None, 3], trackers[None, :, 3])

    w = np.maximum(0, xx2 - xx1)
    h = np.maximum(0, yy2 - yy1)
    intersection = w * h

    area1 = (
        (detections[:, 2] - detections[:, 0]) *
        (detections[:, 3] - detections[:, 1])
    )

    area2 = (
        (trackers[:, 2] - trackers[:, 0]) *
        (trackers[:, 3] - trackers[:, 1])
    )

    union = area1[:, None] + area2[None, :] - intersection

    return intersection / np.maximum(union, 1e-6)


def convert_bbox_to_z(bbox):
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2
    y = bbox[1] + h / 2

    return np.array([
        [x],
        [y],
        [w * h],
        [w / h]
    ])


def convert_x_to_bbox(x):
    w = np.sqrt(max(0, x[2] * x[3]))
    h = x[2] / max(w, 1e-6)

    return np.array([
        x[0] - w / 2,
        x[1] - h / 2,
        x[0] + w / 2,
        x[1] + h / 2
    ]).reshape(1, 4)


class KalmanBoxTracker:

    count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])

        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])

        self.kf.R[2:, 2:] *= 10
        self.kf.P[4:, 4:] *= 1000
        self.kf.P *= 10
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)

        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count

        self.time_since_update = 0
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self):
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0

        self.kf.predict()

        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1

        return convert_x_to_bbox(self.kf.x)

    def get_state(self):
        return convert_x_to_bbox(self.kf.x)


class Sort:

    def __init__(
        self,
        max_age=30,
        min_hits=3,
        iou_threshold=0.3
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, detections=np.empty((0, 5))):

        self.frame_count += 1

        detections = np.asarray(detections, dtype=float).reshape(-1, 5)

        predicted = []

        for tracker in self.trackers:
            predicted.append(tracker.predict()[0])

        predicted = np.asarray(predicted).reshape(-1, 4)

        if len(predicted) > 0:
            predicted[:, 2] = np.maximum(predicted[:, 2], predicted[:, 0] + 1e-6)
            predicted[:, 3] = np.maximum(predicted[:, 3], predicted[:, 1] + 1e-6)

        matched = []
        unmatched_detections = list(range(len(detections)))
        unmatched_trackers = list(range(len(predicted)))

        if len(detections) > 0 and len(predicted) > 0:

            iou_matrix = iou_batch(detections[:, :4], predicted)

            row_indices, col_indices = linear_sum_assignment(-iou_matrix)

            for row, col in zip(row_indices, col_indices):
                if iou_matrix[row, col] < self.iou_threshold:
                    continue

                matched.append((row, col))
                unmatched_detections.remove(row)
                unmatched_trackers.remove(col)

        for detection_index, tracker_index in matched:
            self.trackers[tracker_index].update(
                detections[detection_index, :4]
            )

        for index in unmatched_detections:
            self.trackers.append(
                KalmanBoxTracker(detections[index, :4])
            )

        results = []

        for tracker in reversed(self.trackers):

            if (
                tracker.time_since_update < 1
                and (
                    tracker.hit_streak >= self.min_hits
                    or self.frame_count <= self.min_hits
                )
            ):
                bbox = tracker.get_state()[0]

                results.append(
                    np.concatenate((bbox, [tracker.id])).reshape(1, -1)
                )

            if tracker.time_since_update > self.max_age:
                self.trackers.remove(tracker)

        if len(results) > 0:
            return np.concatenate(results)

        return np.empty((0, 5))
