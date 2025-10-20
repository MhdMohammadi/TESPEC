from sklearn.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
import torch
import numpy as np
from scipy import ndimage


def abs_rel_diff(y_input, y_target, eps = 1e-6):
    abs_diff = np.abs(y_target-y_input)
    return (abs_diff[~np.isnan(abs_diff)]/(y_target[~np.isnan(y_target)]+eps)).mean()

def squ_rel_diff(y_input, y_target, eps = 1e-6):
    abs_diff = np.abs(y_target-y_input)
    is_nan = np.isnan(abs_diff)
    return (abs_diff[~is_nan]**2/(y_target[~is_nan]**2+eps)).mean()

def rms_linear(y_input, y_target):
    abs_diff = np.abs(y_target-y_input)
    is_nan = np.isnan(abs_diff)
    return np.sqrt((abs_diff[~is_nan]**2).mean())

def scale_invariant_error(y_input, y_target):
    log_diff = np.abs(y_target-y_input)
    is_nan = np.isnan(log_diff)
    return (log_diff[~is_nan]**2).mean()-(log_diff[~is_nan].mean())**2

def mean_error(y_input, y_target):
    abs_diff = np.abs(y_target-y_input)
    return abs_diff[~np.isnan(abs_diff)].mean()

def median_error(y_input, y_target):
    abs_diff = np.abs(y_target-y_input)
    return np.median(abs_diff[~np.isnan(abs_diff)])

def mse(y_input, y_target):
    N, C, H, W = y_input.shape
    assert(C == 1 or C == 3)
    sum_mse_over_batch = 0.

    for i in range(N):
        sum_mse_over_batch += mean_squared_error(
            y_input[i, 0, :, :][~np.isnan(y_target[i, 0, :, :])], y_target[i, 0, :, :][~np.isnan(y_target[i, 0, :, :])])

        if C == 3:  # color
            sum_mse_over_batch += mean_squared_error(
                y_input[i, 1, :, :][~np.isnan(y_target[i, 1, :, :])], y_target[i, 1, :, :][~np.isnan(y_target[i, 1, :, :])])
            sum_mse_over_batch += mean_squared_error(
                y_input[i, 2, :, :][~np.isnan(y_target[i, 2, :, :])], y_target[i, 2, :, :][~np.isnan(y_target[i, 2, :, :])])

    mean_mse = sum_mse_over_batch / (float(N))
    if C == 3:
        mean_mse /= 3.0

    return mean_mse


def structural_similarity(y_input, y_target):
    N, C, H, W = y_input.shape
    assert(C == 1 or C == 3)
    # N x C x H x W -> N x W x H x C -> N x H x W x C
    y_input = np.swapaxes(y_input, 1, 3)
    y_input = np.swapaxes(y_input, 1, 2)
    y_target = np.swapaxes(y_target, 1, 3)
    y_target = np.swapaxes(y_target, 1, 2)
    sum_structural_similarity_over_batch = 0.
    for i in range(N):
        if C == 3:
            sum_structural_similarity_over_batch += ssim(
                y_input[i, :, :, :], y_target[i, :, :, :], multichannel=True)
        else:
            sum_structural_similarity_over_batch += ssim(
                y_input[i, :, :, 0], y_target[i, :, :, 0])

    return sum_structural_similarity_over_batch / float(N)

class Metrics:
    def __init__(self, metric_cfg):
        self.min_depth = metric_cfg.min_depth
        self.max_depth = metric_cfg.max_depth
        self.reset()
     
    def reset(self):
        self.abs_err = []
        self.abs_rel = []
        self.sq_rel = []
        self.rmse = []
        self.rmse_log = []
        self.silog = []
        self.log_10 = []
        self.a1 = []
        self.a2 = []
        self.a3 = []
    
    def update_batch(self, predict, ground_truth):
        b, h, w = predict.shape
        predict = predict.reshape((b, -1))
        ground_truth = ground_truth.reshape((b, -1))
        
        for i in range(b):
            pred = predict[i]
            gt = ground_truth[i]
            mask = np.isnan(gt)
 
            pred = pred[~mask]
            gt = gt[~mask]

            thresh = np.maximum((gt / pred), (pred / gt))
            self.a1.append((thresh < 1.25).mean())
            self.a2.append((thresh < 1.25 ** 2).mean())
            self.a3.append((thresh < 1.25 ** 3).mean())

            diff = gt - pred
            diff_log = np.log(gt) - np.log(pred)
            
            self.abs_err.append((np.abs(diff)).mean())
            self.abs_rel.append((np.abs(diff) / gt).mean())
            self.sq_rel.append(((diff ** 2) / gt).mean())
            self.rmse.append(np.sqrt((diff ** 2).mean()))
            self.rmse_log.append(np.sqrt((diff_log ** 2).mean()))
            self.silog.append(np.sqrt((diff_log ** 2).mean() - (diff_log.mean()) ** 2) * 100)
            self.log_10.append((np.abs(np.log10(gt) - np.log10(pred))).mean())


    def get_metrics_summary(self):
        result = {
            f'Abs'    : np.mean(self.abs_err),
            f'AbsRel' : np.mean(self.abs_rel),
            f'SqRel'  : np.mean(self.sq_rel),
            f'RMSE'   : np.mean(self.rmse),
            f'RMSElog': np.mean(self.rmse_log),
            f'SIlog'  : np.mean(self.silog),
            f'Log10'  : np.mean(self.log_10),
            f'a1'     : np.mean(self.a1),
            f'a2'     : np.mean(self.a2),
            f'a3'     : np.mean(self.a3),
        }
        return result
