from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs

ytt_api = YouTubeTranscriptApi()

def extract_video_id(url: str) -> str:
    parsed = urlparse(url)
    if parsed.hostname in {"youtu.be", "www.youtu.be"}:
        return parsed.path.lstrip("/")

    query_params = parse_qs(parsed.query)
    if "v" in query_params:
        return query_params["v"][0]

    return parsed.path.split("/")[-1]

def fetch_youtube_transcript(video_id: str) -> tuple[str, str]:
    fetched_transcript = ytt_api.fetch(video_id)
    complete_script = " ".join(map(lambda x: x['text'], fetched_transcript.to_raw_data()))
    return complete_script
