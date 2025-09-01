import torch
from torch import nn
import torch.utils
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

class MLP(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1) -> None:
        super(MLP, self).__init__()
        self.f1 = nn.Linear(d_model, d_ff)
        self.f2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
    
    def forward(self, x):
        return self.f2(self.dropout(self.gelu(self.f1(x))))
    
class MultiHeadedAttentionLayer(nn.Module):
    def __init__(self, input_dim, attention_heads):
        super(MultiHeadedAttentionLayer,self).__init__()
        assert input_dim % attention_heads == 0
        self.input_dim = input_dim
        self.qkv_transformation = nn.Linear(input_dim, 3 * input_dim, bias=False)
        self.result_projection = nn.Linear(input_dim,input_dim)
        self.attention_heads = attention_heads
        self.mask = None
    
    def forward(self, inputs):
        # if we use multi-headed attention then (B, N+1, H, 3D\\H)
        batch_size, sequence_len = inputs.shape[0], inputs.shape[1]
        qkv = self.qkv_transformation(inputs).view(batch_size, sequence_len,  self.attention_heads, -1).permute(0,2,1,3)

        q, k ,v = qkv.chunk(3, dim=-1)
        # weights is of size (B, H, N+1, N+1)
        weights = torch.functional.F.softmax((q @ k.transpose(-2,-1)) / (self.input_dim ** -0.5), dim=-1)
        # here do the masking
        
        weighted_values = (weights @ v).permute(0, 2, 1, 3).contiguous() # this is of size (B, H, N+1, N+1) x (B, H, N+1, 3D//H) -> (B, N+1, H, 3D//H)
        return self.result_projection(weighted_values.view(inputs.shape))

class LayerNorm(nn.Module):
    def __init__(self, num_features, eps=0.000001):
        super(LayerNorm,self).__init__()
        self.offset = nn.Parameter(torch.zeros(num_features))
        self.scale = nn.Parameter(torch.ones(num_features))
        self.eps = eps
        
    def forward(self, inputs):
        # input is of size (B, N+1, D)
        mean = inputs.mean(dim=-1, keepdim=True)
        std = inputs.std(dim=-1, keepdim=True)
        
        return self.scale * (inputs - mean) / (std + self.eps) + self.offset    
    
class ResidualLayer(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super(ResidualLayer, self).__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, inputs, layer):
        return inputs + self.dropout(layer(self.norm(inputs)))

class MultHeadSelfAttLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultHeadSelfAttLayer, self).__init__()
        self.mh_self_attention = nn.MultiheadAttention(d_model, num_heads, dropout, batch_first=True)
    def forward(self, inputs):
        att_output, _ = self.mh_self_attention(inputs, inputs, inputs)
        return att_output
        

class EncoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, dropout=0.1):
        super(EncoderLayer,self).__init__()
        self.mh_self_attention = MultHeadSelfAttLayer(d_model, num_heads, dropout)
        self.first_residual_layer = ResidualLayer(d_model)
        self.second_residual_layer = ResidualLayer(d_model)
        self.mlp = MLP(d_model, d_ff)
        
    def forward(self, inputs):
        attention_output = self.first_residual_layer(inputs,self.mh_self_attention)
        return self.second_residual_layer(attention_output, self.mlp)

class Encoder(nn.Module):
    def __init__(self, num_encoder_layers, d_model, d_ff, num_heads, dropout=0.1):
        super(Encoder, self).__init__()
        self.encoder_layers = nn.Sequential(*[EncoderLayer(d_model, d_ff, num_heads, dropout) for _ in range(num_encoder_layers)])
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, inputs):
        return self.norm(self.encoder_layers(inputs))

class Patchify(nn.Module):
    def __init__(self, patch_size):
        super(Patchify,self).__init__()
        self.p = patch_size
        self.unfold = torch.nn.Unfold(kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        return self.unfold(x).permute(0, 2, 1)
    
class Unpatchify(nn.Module):
    def __init__(self, patch_size, img_size):
        """
        Args:
            patch_size: Size of each patch (e.g., 16 for 16x16 patches).
            img_size: Size of the original image (H, W).
        """
        super(Unpatchify, self).__init__()
        self.p = patch_size
        self.img_h, self.img_w = img_size

        # Check if the image dimensions are divisible by patch size
        assert self.img_h % self.p == 0 and self.img_w % self.p == 0, \
            "Image dimensions must be divisible by the patch size."

        # Calculate the number of patches along height and width
        self.num_patches_h = self.img_h // self.p
        self.num_patches_w = self.img_w // self.p

        # Fold operation
        self.fold = torch.nn.Fold(output_size=(self.img_h, self.img_w), 
                                  kernel_size=self.p, stride=self.p)

    def forward(self, x):
        """
        Args:
            x: Patches tensor of shape (B, N, patch_size^2), where:
               B: Batch size
               N: Number of patches (H / patch_size * W / patch_size)
               patch_size^2: Number of pixels in each patch
        Returns:
            Reconstructed image of shape (B, C, H, W)
        """
        # Revert permute to match the format for Fold: (B, C * patch_size^2, N)
        x = x.permute(0, 2, 1)

        # Apply Fold operation to reconstruct the image
        img = self.fold(x)
        return img