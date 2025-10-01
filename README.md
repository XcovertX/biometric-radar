# BGT60UTR11AIP Physiological Monitoring

This repository explores the use of Infineon’s **BGT60UTR11AIP mmWave radar** for **non-contact physiological sensing**. The goal is to extract **heart rate variability (HRV)** and **respiration data** from radar signals in real time, enabling health and wellness tracking without the need for wearable sensors.  

## Project Goals
- **Raw Data Capture** – Interface with the BGT60UTR11AIP to collect radar frames for offline and real-time processing.  
- **Signal Processing** – Implement filtering, FFT/ICA-based techniques, and peak detection for identifying micro-motions linked to heartbeat and respiration.  
- **HRV Analysis** – Derive time-domain (RMSSD, SDNN), frequency-domain (LF/HF ratio), and nonlinear (Poincaré plots, entropy) HRV metrics.  
- **Respiration Monitoring** – Track breathing rate and variability with sub-second latency.  
- **Validation** – Compare extracted HRV/respiration signals against reference devices (ECG, respiration belts).  
- **Deployment** – Explore lightweight containerized daemons for embedded systems and potential integration into health monitoring platforms.  

## Planned Architecture
1. **Radar Data Layer** – Low-level driver/daemon for data collection from the BGT60UTR11AIP.  
2. **Preprocessing Layer** – Denoising, range-bin selection, clutter removal, and motion compensation.  
3. **Feature Extraction Layer** – Algorithms for heartbeat and respiration signal isolation.  
4. **Analytics Layer** – HRV metrics, respiration statistics, and visualization.  
5. **Integration Layer** – APIs or MQTT endpoints for streaming data into external dashboards or health applications.  

## Roadmap
- [ ] Build radar data capture pipeline  
- [ ] Implement baseline filtering + motion detection  
- [ ] Develop respiration rate extraction algorithm  
- [ ] Implement HRV extraction and metric calculations  
- [ ] Validate against reference measurements  
- [ ] Package into deployable edge container  

