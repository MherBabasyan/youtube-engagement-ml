"""YouTube Data API v3. The API key is sent only to Google's HTTPS endpoint."""
import csv, io, json, os, re, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError
from concurrent.futures import ThreadPoolExecutor

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def call(method, key, **params):
    assert method in ['channels','videos','playlistItems','commentThreads']
    url = 'https://youtube.googleapis.com/youtube/v3/' + method + '?' + urlencode(params)
    for attempt in range(3):
        request = Request(url, headers={'X-Goog-Api-Key': key})
        try:
            with build_opener(NoRedirect).open(request, timeout=45) as response:
                return json.load(response)
        except HTTPError as error:
            try:
                reason = json.load(error)['error']['errors'][0]['reason']
            except (ValueError, KeyError, IndexError, TypeError):
                reason = 'requestFailed'
            if error.code not in [429,500,502,503,504] or attempt==2:
                raise RuntimeError(f'YouTube API HTTP {error.code} ({reason})') from None
        except (URLError, TimeoutError, ValueError, ConnectionError):
            if attempt==2:
                raise RuntimeError('Connection or JSON error') from None
        time.sleep(1.5*(attempt+1))

def channel(handle,key):
    return call('channels',key,part='snippet,contentDetails',forHandle=handle,
                fields='items(id,snippet/title,contentDetails/relatedPlaylists/uploads)')['items'][0]

def get_ids(playlist,key,count=50):
    ids=[]
    token=None
    while len(ids)<count:
        opts={'pageToken':token} if token else {}
        response=call('playlistItems',key,part='contentDetails',playlistId=playlist,
                      maxResults=min(50,count-len(ids)),fields='nextPageToken,items(contentDetails/videoId)',**opts)
        ids.extend(x['contentDetails']['videoId'] for x in response.get('items',[]))
        token=response.get('nextPageToken')
        if not token or not response.get('items'): break
    return list(dict.fromkeys(ids))[:count]

def details(ids,key):
    result=[]
    for start in range(0,len(ids),50):
        page=call('videos',key,part='snippet,statistics,contentDetails',id=','.join(ids[start:start+50]),
                  fields='items(id,snippet(title,description,channelTitle,channelId,publishedAt,categoryId,tags,liveBroadcastContent),statistics(viewCount,likeCount,commentCount),contentDetails(duration,caption,definition))')
        result.extend(page.get('items',[]))
    return result

def comments(vid,key,limit=50):
    r=call('commentThreads',key,part='snippet',videoId=vid,maxResults=limit,order='relevance',
           textFormat='plainText',fields='items(snippet/topLevelComment/snippet/textDisplay)')
    return [i['snippet']['topLevelComment']['snippet']['textDisplay'] for i in r.get('items',[])]

# Normalize published metadata and remove contacts before creating a local snapshot.
import random, emoji, unicodedata
from collections import Counter

def sanitize(text):
    text=re.sub(r'https?://\S+|www\.\S+|\S+@\S+\.\S+|@[^\s,;:!?]+', ' ', text or '', flags=re.I)
    return ' '.join(text.split())

def video_rows(handle,topic,pack):
    owner=pack['channel']['id']
    uploads=pack['channel']['contentDetails']['relatedPlaylists']['uploads']
    for v in pack['videos']:
        s,stat,d=v['snippet'],v['statistics'],v['contentDetails']
        yield dict(video_id=v['id'],handle=handle,topic=topic,playlist=uploads,owner=owner,
                   channel_id=s['channelId'],channel=s['channelTitle'],title=s['title'],
                   description=sanitize(s.get('description','')),tags_n=len(s.get('tags',[])),
                   tags_missing='tags' not in s,publishedAt=s['publishedAt'],
                   live=s.get('liveBroadcastContent','none'),duration=d.get('duration'),
                   caption=d.get('caption'),definition=d.get('definition'),
                   **{k:stat.get(k) for k in ['viewCount','likeCount','commentCount']})

def choose_examples(pack,per_channel=16):
    vids=[v['id'] for v in pack['videos']
          if v['snippet']['channelId']==pack['channel']['id']
          and int(v['statistics'].get('commentCount',0))>=20
          and int(v['statistics'].get('viewCount',0))>0 and 'likeCount' in v['statistics']]
    random.Random(123).shuffle(vids)
    return vids[:per_channel]

def bag(vid,lines):
    # Only aggregate token frequencies are kept. No raw comment, author name or user ID.
    words,icons=Counter(),Counter()
    rows=list(dict.fromkeys(' '.join(s.split()) for s in lines if s.strip()))
    for line in rows:
        s=unicodedata.normalize('NFKC',sanitize(line)).casefold()
        for item in emoji.emoji_list(s):
            code='_'.join(f'{ord(c):x}' for c in item['emoji'] if ord(c)!=0xfe0f)
            icons['e_'+code]+=1
        words.update(re.findall(r'[^\W\d_]{2,}',emoji.replace_emoji(s,replace=' ')))
    # Drop words occurring only once in a video. No original phrases or word order.
    return dict(video_id=vid,n_raw=len(lines),n_unique=len(rows),
                words={k:n for k,n in words.items() if n>=2},icons=dict(icons))

def write_data(path,obj):
    with open(path,'wt',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2)

def read_data(path):
    with open(path,'rt',encoding='utf8') as f:
        return json.load(f)

def collect_fresh(key,groups,destination,per_channel=16,n_videos=50):
    """Fresh run in a separate folder. Keep the original data intact."""
    dst=Path(destination)
    dst.mkdir(parents=True,exist_ok=False)
    raw,bags,errors=[],[],[]
    for topic,handles in groups.items():
        for h in handles:
            info=channel(h,key)
            ids=get_ids(info['contentDetails']['relatedPlaylists']['uploads'],key,n_videos)
            pack={'channel':info,'videos':details(ids,key)}
            raw.extend(video_rows(h,topic,pack))
            for vid in choose_examples(pack,per_channel):
                try: bags.append(bag(vid,comments(vid,key,100)))
                except RuntimeError as exc:
                    if 'commentsDisabled' not in str(exc) and 'videoNotFound' not in str(exc):
                        raise
                    errors.append([vid,str(exc)])
            write_data(dst/'videos.json',raw)
            write_data(dst/'comments.json',bags)
            print(h,len(raw),len(bags))
    meta={'as_of_utc':datetime.now(timezone.utc).isoformat(),'errors':errors}
    (dst/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    return dst

if __name__=='__main__':
    from dotenv import load_dotenv
    from getpass import getpass
    root=Path(__file__).resolve().parent
    load_dotenv(root/'.env')
    token=os.getenv('YOUTUBE_API_KEY') or os.getenv('API_KEY') or getpass('YouTube API key: ')
    channels=json.loads((root/'channels.json').read_text(encoding='utf8'))
    collect_fresh(token,channels,root/datetime.now(timezone.utc).strftime('refresh_%Y%m%d_%H%M%S'))
