"""Additional visible arrival context carries partial-evidence status only."""
import re
from arrival_audit import arrival, ENTITY
from landmarks import VOC,RVOC,COLORS
def context_requirements(text):
    clause=arrival(text)
    out=[]
    for match in ENTITY.finditer(clause):
        noun=match[1]
        if noun not in VOC and noun not in RVOC:continue
        words=clause[:match.start()].split()
        if re.search(r'\b(?:past|leave|exit|away from|behind you) (?:the |a )?$',clause[:match.start()]):continue
        color=words[-1] if words and words[-1] in COLORS else None
        room=noun in RVOC
        q=dict(kind='room' if room else 'object',target=(RVOC if room else VOC)[noun],noun=noun,
               relation='inside' if room else 'visible',color=None if room else color,clause=match.group(),
               method='literal_arrival_context')
        if q not in out:out.append(q)
    return out
