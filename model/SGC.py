import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



class FourierUnit_modified(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, spatial_scale_factor=None,
                 spatial_scale_mode='bilinear', fft_norm='ortho'):
        super().__init__()

  
        self.in_channels = in_channels
        self.out_channels = out_channels 
        self.groups = groups


        self.loc_encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1)
        )

        self.channel_adapter = nn.Conv2d(
            in_channels * 2,  
            in_channels * 2, 
            kernel_size=1,
            groups=groups
        )      
        self.spectral_processor = nn.Sequential(
            nn.Conv2d(in_channels * 2 + 1, in_channels * 2, 3, padding=4, dilation=4, groups=1),
            nn.ReLU(),
            nn.Conv2d(in_channels * 2, in_channels * 2, 1, groups=groups)
        )


        self.lambda_gate = nn.Parameter(torch.tensor(0.5))

        self.output_proj = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=1
        )

        self.spatial_scale_factor = spatial_scale_factor
        self.spatial_scale_mode = spatial_scale_mode
        self.fft_norm = fft_norm

    def _get_coordinate_grid(self, height, width):

        y_coords = torch.linspace(-1, 1, height, device=self.loc_encoder[0].weight.device)
        x_coords = torch.linspace(-1, 1, width, device=self.loc_encoder[0].weight.device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        return torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)  # [1, 2, H, W]

    def forward(self, x):

        orig_size = x.shape[-2:]

        if self.spatial_scale_factor is not None:
            x = F.interpolate(x, scale_factor=self.spatial_scale_factor,
                              mode=self.spatial_scale_mode, align_corners=False)

        fft_rep = torch.fft.rfftn(x, dim=(-2, -1), norm=self.fft_norm)
        real, imag = fft_rep.real, fft_rep.imag  

        _, _, H_freq, W_freq = real.shape
        coord_grid = self._get_coordinate_grid(H_freq, W_freq)
        loc_map = self.loc_encoder(coord_grid).expand(x.size(0), -1, -1, -1)  

        spectral_feats = torch.cat([
            self.channel_adapter(torch.cat([real, imag], dim=1)),  
            loc_map  
        ], dim=1)  

        min_size = 11  
        H_freq, W_freq = spectral_feats.shape[-2:]
        
        if H_freq < min_size or W_freq < min_size:

            scale_h = max(1.0, min_size / H_freq)
            scale_w = max(1.0, min_size / W_freq)
            

            spectral_feats_resized = F.interpolate(
                spectral_feats, 
                scale_factor=(scale_h, scale_w), 
                mode='bilinear', 
                align_corners=False
            )

            processed_feats_resized = self.spectral_processor(spectral_feats_resized)

            processed_feats = F.interpolate(
                processed_feats_resized,
                size=(H_freq, W_freq),
                mode='bilinear',
                align_corners=False
            )
        else:
            processed_feats = self.spectral_processor(spectral_feats)  

        alpha = torch.sigmoid(self.lambda_gate)
        mixed_feats = alpha * torch.cat([real, imag], dim=1) + (1 - alpha) * processed_feats


        real_out, imag_out = torch.chunk(mixed_feats, 2, dim=1) 
        restored = torch.fft.irfftn(
            torch.complex(real_out, imag_out),
            s=x.shape[-2:], 
            dim=(-2, -1),
            norm=self.fft_norm
        ) 


        if self.spatial_scale_factor is not None:
            restored = F.interpolate(restored, size=orig_size,
                                     mode=self.spatial_scale_mode, align_corners=False)


        output = self.output_proj(restored + x)  

        return output
