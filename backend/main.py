from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from textblob import TextBlob
import pretty_midi
import numpy as np
import soundfile as sf
import uuid

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- INPUT ----------
class MusicInput(BaseModel):
    mood_text: str
    genres: list[str]
    tempo: int


# ---------- MOOD ----------
def detect_mood(text):
    p = TextBlob(text).sentiment.polarity
    if p > 0.4:
        return "happy", [60, 62, 64, 67, 69]
    elif p > 0:
        return "calm", [62, 64, 67, 69, 71]
    elif p > -0.4:
        return "sad", [57, 60, 64, 67, 69]
    else:
        return "dark", [52, 55, 59, 62, 64]


# ---------- MUSIC ----------
def generate_music(scale, tempo):
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)

    piano = pretty_midi.Instrument(
        program=pretty_midi.instrument_name_to_program(
            "Acoustic Grand Piano"
        )
    )

    time = 0.0
    beat = 60 / tempo

    for _ in range(32):
        pitch = np.random.choice(scale)
        note = pretty_midi.Note(
            velocity=90,
            pitch=pitch,
            start=time,
            end=time + beat
        )
        piano.notes.append(note)
        time += beat

    midi.instruments.append(piano)

    audio = midi.synthesize(fs=44100)
    filename = f"music_{uuid.uuid4().hex}.wav"
    sf.write(filename, audio, 44100)

    return filename


# ---------- API ----------
@app.post("/generate")
def generate(data: MusicInput):
    mood, scale = detect_mood(data.mood_text)
    file = generate_music(scale, data.tempo)

    return {
        "detected_mood": mood,
        "file_name": file
    }


@app.get("/play/{file_name}")
def play(file_name: str):
    return FileResponse(file_name, media_type="audio/wav")
