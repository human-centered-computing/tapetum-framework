# Retinex-Tapetum-Basic-Attention

**Güncel deney sözleşmesi (T22):** RGB Dikkat Ağı doğrudan yansıma girdisi almaz. Düşük ışık RGB (3), aydınlatma RGB (3), karanlık (1), RGB özellikleri (15) = 22 kanal; 22→64→64→3. Aşağıdaki T25/HF26 açıklamaları tarihsel sürümlerdir. Ortak Refinement ve uzamsal güçlendirme değişmez.

DecomNet + RGB Attention only. D remains an input cue. L_t=clip(L+T,0,1); no learned or analytic spatial multiplication. No Refinement. Independent official Train/Test, 100 epochs, LR .001 then .0001 after 20. Only selected learned modules exist.
