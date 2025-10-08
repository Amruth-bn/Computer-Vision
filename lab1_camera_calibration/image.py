import os
import numpy as np
import cv2

class Image:
    refine_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    def __init__(self, image_name, square_size=0.03, debug=False):
        image_path = os.path.join("imgs", image_name)  # Ensure correct path
        self.image = cv2.imread(image_path)
        
        if self.image is None:
            raise ValueError(f"Error: Could not load {image_path}. Check if the file exists!")
        
        self.square_size = square_size
        self.rows = 8
        self.cols = 6
        self.im_pts = self.locate_landmark()
        self.plane_pts = self.get_landmark_world_coordinate()
        self.H = self.compute_homography()
        self.V = self.construct_v()
        self.K = self.compute_intrinsic()
        self.debug = debug
        self.im_name = image_name

    def locate_landmark(self, draw_corners=False):
        print("Locating chessboard corners...")  # Debug message
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, (self.rows, self.cols), None)

        if not ret:
           raise ValueError(f"Chessboard corners NOT detected in {self.im_name}!")

        print(f"Chessboard corners detected: {len(corners)}")  # Debug message
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), Image.refine_criteria)
        return corners.squeeze()

    def get_landmark_world_coordinate(self):
        world_coordinates = np.zeros((self.rows * self.cols, 2), dtype=np.float32)
        for i in range(self.rows):
            for j in range(self.cols):
                idx = i * self.cols + j
                world_coordinates[idx] = [j * self.square_size, i * self.square_size]
        return world_coordinates

    def normalize_trans(self, points):
        mean = np.mean(points, axis=0)
        std_dev = np.mean(np.linalg.norm(points - mean, axis=1))
        s = np.sqrt(2) / std_dev
        T = np.array([
            [s, 0, -s * mean[0]],
            [0, s, -s * mean[1]],
            [0, 0, 1]
        ])
        return T

    def homogenize(self, points):
        re = np.ones((points.shape[0], 3))
        re[:, :2] = points
        return re

    def compute_homography(self):
        print("Computing homography...")  # Debug message
        T_norm_im = self.normalize_trans(self.im_pts)
        T_norm_plane = self.normalize_trans(self.plane_pts)
        norm_im_pts = (T_norm_im @ self.homogenize(self.im_pts).T).T
        norm_plane_pts = (T_norm_plane @ self.homogenize(self.plane_pts).T).T
        Q = []
        for i in range(norm_im_pts.shape[0]):
            X, Y = norm_plane_pts[i][:2]
            u, v = norm_im_pts[i][:2]
            Q.append([X, Y, 1, 0, 0, 0, -u * X, -u * Y, -u])
            Q.append([0, 0, 0, X, Y, 1, -v * X, -v * Y, -v])
        Q = np.array(Q)
        U, S, Vt = np.linalg.svd(Q)
        H_norm = Vt[-1].reshape(3, 3)
        H = np.linalg.inv(T_norm_im) @ H_norm @ T_norm_plane
        print(f"Homography matrix:\n{H}")  # Debug message
        return H / H[2, 2]

    def construct_v(self):
        h1, h2 = self.H[:, 0], self.H[:, 1]
        v12 = np.array([
            h1[0] * h2[0],
            h1[0] * h2[1] + h1[1] * h2[0],
            h1[1] * h2[1],
            h1[2] * h2[0] + h1[0] * h2[2],
            h1[2] * h2[1] + h1[1] * h2[2],
            h1[2] * h2[2]
        ])
        v11_v22 = np.array([
            h1[0] ** 2 - h2[0] ** 2,
            2 * (h1[0] * h1[1] - h2[0] * h2[1]),
            h1[1] ** 2 - h2[1] ** 2,
            2 * (h1[2] * h1[0] - h2[2] * h2[0]),
            2 * (h1[2] * h1[1] - h2[2] * h2[1]),
            h1[2] ** 2 - h2[2] ** 2
        ])
        return np.vstack((v12, v11_v22))

    def compute_intrinsic(self):
        print("Computing intrinsic parameters...")
        U, S, Vt = np.linalg.svd(self.V)
        b = Vt[-1]
        return b

print("Script started...")  # Debug message at the beginning

if __name__ == "__main__":
    print("Running Image processing...")
    img = Image("img0.jpg")  # Use an image from your dataset
    print("Image object created successfully!")
    print("Intrinsic Parameters b:", img.K)
