
import numpy as np


class Affine():


    def estimate_affine(self, pts_s, pts_t):
        ''' ESTIMATE_AFFINE
            Estimate affine transformation by the given points
            correspondences.
            Input arguments:
            - pts : points in target image
            - pts_tilde : points in source image
            Outputs:
            - A, t : the affine transformation, A is a 2x2 matrix
            that indicates the rotation and scaling transformation,
            t is a 2x1 vector determines the translation
            Method:
            To estimate an affine transformation between two images,
            at least 3 corresponding points are needed.
            In this case, 6-parameter affine transformation are taken into
            consideration, which is shown as follows:
            | x' | = | a b | * | x | + | tx |
            | y' |   | c d |   | y |   | ty |
            For 3 corresponding points, 6 equations can be formed as below:
            | x1 y1 0  0  1 0 |       | a  |       | x1' |
            | 0  0  x1 y1 0 1 |       | b  |       | y1' |
            | x2 y2 0  0  1 0 |   *   | c  |   =   | x2' |
            | 0  0  x2 y2 0 1 |       | d  |       | y2' |
            | x3 y3 0  0  1 0 |       | tx |       | x3' |
            | 0  0  x3 y3 0 1 |       | ty |       | y3' |
            |------> M <------|   |-> theta <-|   |-> b <-|
            Solve the equation to compute theta by:  theta = M \ b
            Thus, affine transformation can be obtained as:
            A = | a b |     t = | tx |
                | c d |         | ty |
        '''
        # Get the number of corresponding points
        pts_num = pts_s.shape[1]
        assert pts_t.shape[1] == pts_num, "Source and target keypoints must have the same number of points."
        # Initialize the matrix M,
        # M has 6 columns, since the affine transformation
        # has 6 parameters in this case
        M = np.zeros((2 * pts_num, 6))
        for i in range(pts_num):
            # Form the matrix m
            temp = [[pts_s[0, i], pts_s[1, i], 0, 0, 1, 0],
                    [0, 0, pts_s[0, i], pts_s[1, i], 0, 1]]
            M[2 * i: 2 * i + 2, :] = np.array(temp, dtype=object)
        # Form the matrix b,
        # b contains all known target points
        # print("Target Shape",pts_t.shape)
        b = pts_t.T.reshape((2 * pts_num, 1))
        try:
            # Solve the linear equation
            theta = np.linalg.lstsq(M, b, rcond=None)[0]
            # Form the affine transformation
            A = theta[:4].reshape((2, 2))
            t = theta[4:]
        except np.linalg.linalg.LinAlgError:
            # If M is singular matrix, return None
            # print("Singular matrix.")
            A = None
            t = None
        return A, t


