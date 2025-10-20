import torch
import math

class DynamicImage():
    def __init__(self, config):
        self.config = config
        self.image_state = None
        self.weights = None
        self.time_step = self.config.time_step
        self.cutoff_frequency = self.config.cutoff_frequency
        self.events_per_frame = self.config.events_per_frame
        self.low_percentile = self.config.low_percentile
        self.high_percentile = self.config.high_percentile
        self.max_abs_value = self.config.max_abs_value

    
    def reset(self, target_image: torch.Tensor = None, weights: torch.Tensor = None):
        if target_image is None:
            self.image_state = None
            self.weights = None
        else:
            self.image_state = target_image.squeeze(1)            
            self.weights = weights   
        
    def update_separated(self, events):
        self.image_state = events.clone()

    def update_gs(self, events):
        b, c, h, w = events.shape
        if self.image_state is None:
            self.image_state = torch.zeros((b, h, w)).to(events.device)
            self.weights = torch.ones((b, h, w)).to(events.device)
        
        pos_events = events[:, :c//2]
        neg_events = events[:, c//2:]
        diff_events = pos_events - neg_events
        
        for i in range (c//2):
            tmp_events = diff_events[:, i]

            # Optimized to be faster
            self.weights *= math.exp(-self.cutoff_frequency * self.time_step)
            mask = (tmp_events != 0) * 1.0
            beta = mask * self.weights + (1 - mask) * 1.0
            self.image_state = beta * self.image_state + tmp_events
            self.weights = mask * 1 + (1 - mask) * self.weights
            

    def update_long_accumulated(self, events):
        b, c, h, w = events.shape
        if self.image_state is None:
            self.image_state = torch.zeros((b, h, w)).to(events.device)
        
        pos_events = events[:, :c//2]
        neg_events = events[:, c//2:]
        diff_events = pos_events - neg_events
        
        for i in range (c//2):
            tmp_events = diff_events[:, i]
     
            # Optimized to be faster
            curr_events_num = torch.abs(tmp_events).sum(dim=(1, 2)).view(-1, 1, 1)
            beta = torch.exp(-self.cutoff_frequency * (curr_events_num / self.events_per_frame) * self.time_step)
            self.image_state = beta * self.image_state + tmp_events
            self.image_state = torch.clip(self.image_state, min=-self.max_abs_value, max=self.max_abs_value)

     
    def update(self, events):
        if self.config.mode == 'separated':
            self.update_separated(events=events)
        if self.config.mode == 'short_accumulated':
            self.update_short_accumulated(events=events)
        if self.config.mode == 'long_accumulated':
            self.update_long_accumulated(events=events)
        if self.config.mode == 'gray_scale':
            self.update_gs(events)
        
    def normalize(self, image_state):
        b, h, w = image_state.shape
        flatten_image = image_state.view(b, -1)
        min_vals = torch.quantile(flatten_image, self.low_percentile, dim=1).view(b, -1)
        max_vals = torch.quantile(flatten_image, self.high_percentile, dim=1).view(b, -1)
        normalized_flatten_image = torch.clip((flatten_image - min_vals) / (max_vals - min_vals + 1e-5), 0.0, 1.0)
        normalized_image = normalized_flatten_image.view(b, h, w)
        return normalized_image
    
    def get(self, normalization=False):
        output = None
        if self.image_state is None:
            return None
        if self.config.mode == 'separated' :
            output = self.image_state
        else:
            output = self.image_state
            if normalization:
                output = self.normalize(output)
            output = output.unsqueeze(1)
        return output.clone()

    def get_weights(self):
        output = self.weights
        return output.clone()
