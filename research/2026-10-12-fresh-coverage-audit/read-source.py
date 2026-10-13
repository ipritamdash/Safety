"""Read-only primary-source acquisition. Files are scratch evidence, not model execution."""
import argparse, datetime, hashlib, io, json, pathlib, urllib.request
from lxml import html
from pypdf import PdfReader

parser = argparse.ArgumentParser()
parser.add_argument('url')
parser.add_argument('--name', required=True)
args = parser.parse_args()
root = pathlib.Path('/tmp/fresh-coverage-primary-text')
root.mkdir(exist_ok=True)
request = urllib.request.Request(args.url, headers={'User-Agent': 'Research source reader'})
record = {'url': args.url, 'accessed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'name': args.name}
try:
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read(30_000_001)
        record.update(final_url=response.url, content_type=response.headers.get('Content-Type'))
    if len(raw) > 30_000_000:
        raise ValueError('Response exceeds 30 MB acquisition bound; not a complete read')
    record['sha256'] = hashlib.sha256(raw).hexdigest()
    if raw.startswith(b'%PDF'):
        pdf = PdfReader(io.BytesIO(raw))
        blocks = ['[PDF PAGE %d]\n%s' % (i+1, page.extract_text()) for i,page in enumerate(pdf.pages)]
    else:
        tree = html.fromstring(raw)
        for e in tree.xpath('//script|//style|//nav|//footer|//header'):
            e.drop_tree()
        blocks = []
        # arXiv HTML blocks, or ordinary document text if not available.
        sections = tree.xpath('//article')
        scope = sections[0] if sections else tree
        for e in scope.xpath('.//h1|.//h2|.//h3|.//h4|.//h5|.//p|.//table|.//figcaption|.//pre'):
            if any(a.tag in ('p','table','pre') for a in e.iterancestors()):
                continue
            text = ' '.join(e.text_content().split())
            if text:
                blocks.append(text)
        if not blocks:
            blocks = [scope.text_content()]
    output = '\n\n'.join('[BLOCK %d] %s' % (i+1,b) for i,b in enumerate(blocks))
    path = root/(args.name+'.txt')
    path.write_text(output)
    record.update(status='acquired_not_yet_read', chars=len(output), blocks=len(blocks), scratch_path=str(path))
except Exception as error:
    record.update(status='access_failed', error=str(error))
(root/(args.name+'.json')).write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record))
