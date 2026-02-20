from os import pipe 
from diffusers import StableDiffusionPipeline 
import torch 
m_id = "sd-legacy/stable-diffusion-v1-5" 
pipe=StableDiffusionPipeline.from_pretrained(m_id) 
pipe=pipe.to("cuda") #cpu 

prompt = "an astronut riding a horse in the moon" 
image =pipe(prompt).images[0] 
display(image) 

