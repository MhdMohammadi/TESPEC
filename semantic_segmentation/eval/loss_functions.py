import torch
import torch.nn.functional as F


class TaskLoss(torch.nn.Module):
    def __init__(self, loss_cfg):
        super(TaskLoss, self).__init__()
        self.losses = loss_cfg.task_loss

        ## TODO: No use for next variables! 
        self.weight = torch.Tensor(loss_cfg.weight)
        self.gamma = loss_cfg.gamma
        self.alpha = loss_cfg.alpha
        
        self.ignore_index = loss_cfg.ignore_index
        self.dice_loss = DiceLoss(weight=self.weight, num_classes=loss_cfg.num_classes, ignore_index=loss_cfg.ignore_index)
        self.ce_loss = torch.nn.CrossEntropyLoss(weight=self.weight, ignore_index=loss_cfg.ignore_index)

    def forward(self, predict, target):
        total_loss = 0
        l_1, l_2 = 0, 0
        if 'dice' in self.losses:
            l_1 = self.dice_loss(predict, target)
        if 'cross_entropy' in self.losses:
            l_2 = self.ce_loss(predict, target)
        
        return l_1 + l_2


class symJSDivLoss(torch.nn.Module):
    def __init__(self, ):
        super(symJSDivLoss, self).__init__()
        self.KLDivLoss = torch.nn.KLDivLoss()

    def forward(self, predict, target):
        total_loss = 0
        total_loss += 0.5 * self.KLDivLoss(predict.softmax(dim=1).clamp(min=1e-10).log(), target.softmax(dim=1).clamp(min=1e-10))
        total_loss += 0.5 * self.KLDivLoss(target.softmax(dim=1).clamp(min=1e-10).log(), predict.softmax(dim=1).clamp(min=1e-10))

        return total_loss


"""
Adapted from https://github.com/Guocode/DiceLoss.Pytorch.git
"""
def make_one_hot(input, num_classes):
    """Convert class index tensor to one hot encoding tensor.
    Args:
         input: A tensor of shape [N, 1, *]
         num_classes: An int of number of class
    Returns:
        A tensor of shape [N, num_classes, *]
    """

    result = F.one_hot(input, num_classes=num_classes).permute(0, 3, 1, 2)

    return result


"""
Adapted from https://github.com/Guocode/DiceLoss.Pytorch.git
"""
class BinaryDiceLoss(torch.nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth=1, p=2):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.p = p

    def forward(self, predict, target):
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        num = torch.sum(torch.mul(predict, target))*2 + self.smooth
        den = torch.sum(predict.pow(self.p) + target.pow(self.p)) + self.smooth

        dice = num / den
        loss = 1 - dice
        return loss


"""
Adapted from https://github.com/Guocode/DiceLoss.Pytorch.git
"""
class DiceLoss(torch.nn.Module):
    """Dice loss, need one hot encode input
    Args:
        weight: An array of shape [num_classes,]
        ignore_index: class index to ignore
        predict: A tensor of shape [N, C, *]
        target: A tensor of same shape with predict
        other args pass to BinaryDiceLoss
    Return:
        same as BinaryDiceLoss
    """
    def __init__(self, weight=None, num_classes=13, ignore_index=None, **kwargs):
        super(DiceLoss, self).__init__()
        self.kwargs = kwargs
        self.weight = weight
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, predict, target):
        mask = target != self.ignore_index
        ## convert ignore index to 0
        target = target * mask
        ## create one hot         
        target = make_one_hot(target, self.num_classes)
        ## remove ignore index, as they've considered as 0
        target = target * mask.unsqueeze(1)

        assert predict.shape == target.shape, 'predict & target shape do not match'
        dice = BinaryDiceLoss(**self.kwargs)
        total_loss = 0
        predict = F.softmax(predict, dim=1)
        # remove the prediction for ignore index
        predict = predict * mask.unsqueeze(1)

        for i in range(target.shape[1]):
            if i != self.ignore_index:
                dice_loss = dice(predict[:, i], target[:, i])
                if self.weight is not None:
                    assert self.weight.shape[0] == target.shape[1], \
                        'Expect weight shape [{}], get[{}]'.format(target.shape[1], self.weight.shape[0])
                    dice_loss *= self.weight[i]
                total_loss += dice_loss

        return total_loss/target.shape[1]



