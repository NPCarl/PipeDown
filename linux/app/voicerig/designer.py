"""Strict local prompt-to-rack client. No audio, profile or transcript is sent."""
import http.client
import json
import os


def parse_settings(text):
    data = json.loads(text)
    if type(data) is not dict or set(data) != {'drive','room','radio','react'}:
        raise ValueError('Expected drive, room, radio and react.')
    for name in ('drive','room'):
        if type(data[name]) not in (int,float) or not 0 <= data[name] <= 1:
            raise ValueError('Invalid '+name+' amount.')
    for name in ('radio','react'):
        if type(data[name]) is not bool:
            raise ValueError('Invalid '+name+' switch.')
    return dict(RigDrive=round(float(data['drive']),2),RigSpace=round(float(data['room']),2),
                RigRadio=data['radio'],RigReact=data['react'])


def design(prompt):
    if not 1 <= len(prompt.strip()) <= 512:
        raise ValueError('Describe the sound in 1 to 512 characters.')
    port = int(os.environ.get('VOICERIG_LLM_PORT','8080'))
    if not 1 <= port <= 65535:
        raise ValueError('Invalid local LLM port.')
    client = http.client.HTTPConnection('127.0.0.1',port,timeout=20)
    rules = ('Design a voice effect. Reply only with a JSON object containing exactly '
             'drive (distortion amount 0 to 1), room (reverb amount 0 to 1), '
             'radio (boolean for bandpass) and react (boolean for level-driven effects).')
    body = json.dumps(dict(model=os.environ.get('VOICERIG_LLM_MODEL','Qwen3-8B'),
                           messages=[dict(role='system',content=rules),dict(role='user',content=prompt)],
                           temperature=.2,max_tokens=256,stream=False,
                           chat_template_kwargs={'enable_thinking':False},
                           response_format={'type':'json_object'}))
    try:
        client.request('POST','/v1/chat/completions',body,{'Content-Type':'application/json'})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f'Local LLM returned HTTP {response.status}.')
        raw = response.read(65537)
        if len(raw)>65536:
            raise ValueError('Local LLM response too large.')
        return parse_settings(json.loads(raw)['choices'][0]['message']['content'])
    finally:
        client.close()
