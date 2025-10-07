import torch
import torchaudio
from diart import SpeakerDiarization
from diart.inference import StreamingInference
from diart.sources import FileAudioSource
from transformers import pipeline
import whisper
import traceback

diarization_pipeline = None
transcription_model = None
sentiment_pipeline = None
summarization_pipeline = None

def load_models():
    """Loads all necessary models into global variables."""
    global diarization_pipeline, transcription_model, sentiment_pipeline, summarization_pipeline
    
    if diarization_pipeline is not None:
        return
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading speaker diarization model...")
    diarization_pipeline = SpeakerDiarization()
    print("Diarization pipeline loaded.")

    print("Loading transcription model (Whisper)...")
    transcription_model = whisper.load_model("base", device=device)
    
    print("Loading sentiment analysis model...")
    sentiment_pipeline = pipeline("sentiment-analysis", device=0 if device == "cuda" else -1)
    
    print("Loading summarization model...")
    summarization_pipeline = pipeline("summarization", device=0 if device == "cuda" else -1)
    
    print("All models loaded.")

def run_analysis_pipeline(filepath, progress_callback):
    """Processes an uploaded audio file."""
    try:
        load_models()
        progress_callback("Step 1/4: Running speaker diarization...")
        
        info = torchaudio.info(filepath)
        audio_source = FileAudioSource(filepath, sample_rate=info.sample_rate)
        inference = StreamingInference(diarization_pipeline, audio_source, do_plot=False)
        diarization_result = inference()
        
        clean_text_for_summary = ""
        results = [] 
        progress_callback("Step 2/4: Transcribing and analyzing sentiment...")
        
        waveform, original_sample_rate = torchaudio.load(filepath)
        if original_sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(original_sample_rate, 16000)
            waveform = resampler(waveform)
        sample_rate = 16000
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        tracks = list(diarization_result.itertracks(yield_label=True))
        for i, (turn, _, speaker) in enumerate(tracks):
            progress_callback(f"Step 2/4: Processing turn {i+1}/{len(tracks)} for {speaker}...")
            start_sample = int(turn.start * sample_rate)
            end_sample = int(turn.end * sample_rate)
            turn_waveform = waveform[0, start_sample:end_sample]
            transcription = transcription_model.transcribe(turn_waveform.numpy(), fp16=torch.cuda.is_available())
            text = transcription['text'].strip()
            if not text:
                continue
            
            clean_text_for_summary += text + " "
            sentiment = sentiment_pipeline(text)[0]
            
            results.append({
                "timestamp": f"{turn.start:.2f}s - {turn.end:.2f}s",
                "speaker": speaker,
                "sentiment": f"{sentiment['label']} ({sentiment['score']:.2f})",
                "text": text
            })
            
        progress_callback("Step 3/4: Generating summary...")
        if len(clean_text_for_summary.split()) < 40:
            summary = "Conversation is too short to summarize."
        else:
            summary_result = summarization_pipeline(clean_text_for_summary, max_length=150, min_length=30, do_sample=False)
            summary = summary_result[0]['summary_text']
            
        progress_callback("Step 4/4: Finalizing results...")
        
        final_data = {"summary": summary, "results": results}
        progress_callback(final_data, is_final=True)
        
    except Exception as e:
        error_message = f"An error occurred during analysis:\n{traceback.format_exc()}"
        progress_callback(error_message, is_final=True)