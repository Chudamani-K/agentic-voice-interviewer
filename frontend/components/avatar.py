"""Animated 2D interviewer avatar with synchronised audio playback.

Why audio and animation live in ONE component:
Streamlit's Python code cannot tell when audio has finished playing. So the
<audio> element and the avatar are in the same small HTML/JS iframe, and the
browser's own audio events drive the animation:
    play            -> speaking animation on
    pause/ended/error -> back to idle
The avatar therefore never "talks" while no sound is playing.

Autoplay: browsers may block audio that starts without a click. If play() is
refused, a "Play question" button is shown instead (the question text is always
shown on the page too).

Streamlit re-runs the page often. Each utterance has an id, and the component
remembers (sessionStorage) which ids already played, so a rerun does not
replay the same question. "Replay" is always available.
"""

import base64
import html
import json

import streamlit.components.v1 as components

AVATAR_HEIGHT = 330

_TEMPLATE = """
<style>
  body { margin: 0; font-family: sans-serif; display: flex; flex-direction: column; align-items: center; }
  #avatar { width: 220px; height: 240px; }
  .eyes { animation: blink 4s infinite; transform-origin: 110px 105px; }
  @keyframes blink { 0%, 94%, 100% { transform: scaleY(1); } 97% { transform: scaleY(0.1); } }
  .body { animation: breathe 4s ease-in-out infinite; transform-origin: 110px 240px; }
  @keyframes breathe { 0%, 100% { transform: scaleY(1); } 50% { transform: scaleY(1.015); } }
  #mouth { transform-origin: 110px 150px; transform: scaleY(0.25); transition: transform 0.15s; }
  .speaking #mouth { animation: talk 0.42s infinite; }
  @keyframes talk {
    0% { transform: scaleY(0.3); } 25% { transform: scaleY(1); } 45% { transform: scaleY(0.5); }
    70% { transform: scaleY(0.9); } 100% { transform: scaleY(0.3); }
  }
  .speaking .head { animation: nod 1.6s ease-in-out infinite; transform-origin: 110px 180px; }
  @keyframes nod { 0%, 100% { transform: rotate(0deg); } 50% { transform: rotate(1.5deg); } }
  #status { font-size: 13px; color: #666; margin: 4px 0; height: 18px; }
  button { font-size: 14px; padding: 6px 14px; border-radius: 6px; border: 1px solid #ccc;
           background: #fff; cursor: pointer; }
</style>

<svg id="avatar" viewBox="0 0 220 240" role="img" aria-label="Interviewer avatar">
  <g class="body">
    <path d="M30 240 Q30 185 110 180 Q190 185 190 240 Z" fill="#3B5B8C"/>
    <path d="M95 182 L110 205 L125 182 Z" fill="#fff"/>
  </g>
  <g class="head">
    <rect x="98" y="155" width="24" height="30" fill="#E8B996"/>
    <ellipse cx="110" cy="110" rx="58" ry="66" fill="#F1C7A5"/>
    <path d="M52 100 Q55 40 110 42 Q165 40 168 100 Q160 70 110 68 Q60 70 52 100 Z" fill="#3A2A20"/>
    <path d="M80 90 Q90 85 100 90" stroke="#3A2A20" stroke-width="3" fill="none"/>
    <path d="M120 90 Q130 85 140 90" stroke="#3A2A20" stroke-width="3" fill="none"/>
    <g class="eyes">
      <circle cx="90" cy="105" r="5" fill="#2B2B2B"/>
      <circle cx="130" cy="105" r="5" fill="#2B2B2B"/>
    </g>
    <path d="M110 112 Q105 128 112 130" stroke="#C99A7A" stroke-width="2" fill="none"/>
    <ellipse id="mouth" cx="110" cy="150" rx="15" ry="9" fill="#8A3B3B"/>
  </g>
</svg>
<div id="status"></div>
<div>
  <button id="play" style="display:none">▶ Play question</button>
  <button id="replay" style="display:none">↻ Replay</button>
</div>
<audio id="audio" preload="auto" __AUDIO_SRC__></audio>

<script>
  const utteranceId = __UTTERANCE_ID__;
  const avatar = document.getElementById("avatar");
  const audio = document.getElementById("audio");
  const status = document.getElementById("status");
  const playButton = document.getElementById("play");
  const replayButton = document.getElementById("replay");
  const hasAudio = audio.hasAttribute("src");

  function setSpeaking(on) {
    avatar.classList.toggle("speaking", on);
    status.textContent = on ? "Speaking…" : (hasAudio ? "Listening" : "__NO_AUDIO_TEXT__");
  }
  // The browser's audio events are the single source of truth for the animation.
  audio.addEventListener("play", () => setSpeaking(true));
  audio.addEventListener("pause", () => setSpeaking(false));
  audio.addEventListener("ended", () => { setSpeaking(false); replayButton.style.display = "inline"; });
  audio.addEventListener("error", () => { setSpeaking(false); status.textContent = "Audio could not be played."; });

  function play() {
    playButton.style.display = "none";
    audio.currentTime = 0;
    audio.play().catch(() => {
      // Autoplay blocked by the browser: wait for a click.
      playButton.style.display = "inline";
      status.textContent = "Click to hear the question";
    });
  }
  playButton.onclick = play;
  replayButton.onclick = play;

  setSpeaking(false);
  if (hasAudio) {
    let alreadyPlayed = false;
    try { alreadyPlayed = sessionStorage.getItem("played:" + utteranceId) === "1"; } catch (e) {}
    if (alreadyPlayed) {
      replayButton.style.display = "inline";
    } else {
      try { sessionStorage.setItem("played:" + utteranceId, "1"); } catch (e) {}
      play();
    }
  }
</script>
"""


def render_avatar(
    audio_bytes: bytes | None,
    utterance_id: str,
    audio_mime: str = "audio/mpeg",
    no_audio_text: str = "Audio unavailable, please read the question",
) -> None:
    """Show the avatar and (if audio is given) speak it once.

    audio_bytes: the TTS audio, or None (avatar stays idle and shows `no_audio_text`).
    utterance_id: unique per spoken text (e.g. the question_id), used to avoid replays on reruns.
    """
    audio_src = ""
    if audio_bytes:
        encoded = base64.b64encode(audio_bytes).decode("ascii")
        audio_src = f'src="data:{audio_mime};base64,{encoded}"'
    page = (
        _TEMPLATE.replace("__AUDIO_SRC__", audio_src)
        .replace("__UTTERANCE_ID__", json.dumps(utterance_id).replace("<", "\\u003c"))
        .replace("__NO_AUDIO_TEXT__", html.escape(no_audio_text))
    )
    components.html(page, height=AVATAR_HEIGHT)
