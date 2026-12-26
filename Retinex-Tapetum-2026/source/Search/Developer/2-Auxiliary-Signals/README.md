# Fixed auxiliary signals
No trainable parameters. Generate independently from frozen DecomNet tensors using
developer.py signals. HF (input luminance), D (darkness from L), and L_HF
(illumination luminance) remain signed or normalized float32 arrays. Do not train
or replace these during Tapetum ablations.
