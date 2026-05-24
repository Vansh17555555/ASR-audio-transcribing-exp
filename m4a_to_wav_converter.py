import os
import re
import logging
import av
import numpy as np
import soundfile as sf

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

MAPPING = {
    "koramangala": "01_koramangala.wav",
    "indiranagar": "02_indiranagar.wav",
    "hsrlayout": "03_hsr_layout.wav",
    "whitefield": "04_whitefield.wav",
    "electroniccity": "05_electronic_city.wav",
    "marathahali": "06_marathahalli.wav",
    "marathahalli": "06_marathahalli.wav",
    "jayanagar": "07_jayanagar.wav",
    "mgroad": "08_mg_road.wav",
    "bellandur": "09_bellandur.wav",
    "malleshwaram": "10_malleshwaram.wav",
    "banashankari": "11_banashankari.wav",
    "hebbal": "12_hebbal.wav",
    "btmlayout": "13_btm_layout.wav",
    "silkboard": "14_silk_board.wav",
    "majestic": "15_majestic.wav",
    "domlur": "16_domlur.wav",
    "rajajinagar": "17_rajajinagar.wav",
    "frazertown": "18_frazer_town.wav",
    "ulsoor": "19_ulsoor.wav",
    "yelahanka": "20_yelahanka.wav",
}

def convert_m4a_to_wav(m4a_path: str, wav_path: str) -> None:
    """
    Decodes an .m4a file using PyAV and writes a resampled 16kHz mono 16-bit PCM .wav file.
    Does not require system FFmpeg installation.
    """
    logging.info(f"Decoding & converting '{os.path.basename(m4a_path)}' to '{os.path.basename(wav_path)}'...")
    container = av.open(m4a_path)
    stream = container.streams.audio[0]
    
    # Configure resampler for 16kHz Mono 16-bit PCM (signed 16-bit)
    resampler = av.AudioResampler(
        format='s16',
        layout='mono',
        rate=16000
    )
    
    samples_list = []
    for frame in container.decode(stream):
        resampled_frames = resampler.resample(frame)
        for r_frame in resampled_frames:
            array = r_frame.to_ndarray()
            samples_list.append(array.flatten())
            
    if samples_list:
        data = np.concatenate(samples_list)
        # Convert int16 samples to float32 between [-1.0, 1.0] for soundfile writing
        data_float = data.astype(np.float32) / 32768.0
        sf.write(wav_path, data_float, 16000, subtype='PCM_16')
        logging.info(f"Successfully wrote converted wav file to '{wav_path}'")
    else:
        raise ValueError(f"No audio samples decoded from {m4a_path}")

def main():
    recordings_dir = "recordings"
    if not os.path.exists(recordings_dir):
        logging.error(f"Directory '{recordings_dir}' does not exist!")
        return

    files = os.listdir(recordings_dir)
    m4a_files = [f for f in files if f.endswith(".m4a")]
    
    if not m4a_files:
        logging.info("No .m4a files found in recordings/. Skipping conversion.")
        return

    logging.info(f"Found {len(m4a_files)} .m4a files in '{recordings_dir}'. Starting conversion to .wav...")
    
    converted_count = 0
    for filename in m4a_files:
        m4a_path = os.path.join(recordings_dir, filename)
        
        # Clean the file name to find match
        stem = os.path.splitext(filename)[0]
        clean_stem = re.sub(r'[\s_\-\d+]', '', stem).lower()
        
        if clean_stem in MAPPING:
            target_wav_name = MAPPING[clean_stem]
            wav_path = os.path.join(recordings_dir, target_wav_name)
            
            try:
                convert_m4a_to_wav(m4a_path, wav_path)
                converted_count += 1
            except Exception as e:
                logging.error(f"Failed to convert '{filename}': {e}")
        else:
            logging.warning(f"No stem mapping found for filename '{filename}' (cleaned: '{clean_stem}')")

    logging.info(f"Completed conversion. Converted {converted_count} files.")

if __name__ == "__main__":
    main()
