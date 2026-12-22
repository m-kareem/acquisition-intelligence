import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit
from html.parser import HTMLParser
class Parser(HTMLParser):
 def __init__(self):
  super().__init__();self.sections=[];self.tag=''
 def handle_starttag(self,t,a):
  if t=='section':self.sections.append([])
  if t in ['h3','p']:self.tag=t;self.buf=''
 def handle_data(self,d):
  if self.tag:self.buf+=d
 def handle_endtag(self,t):
  if self.tag==t:self.sections[-1].append((t,self.buf));self.tag=''
p=Parser();p.feed(open('index.html').read())
data=json.loads(open('curves.js').read().split(' = ')[1][:-1])['Harbor']
c=Canvas('Acquisition_Report.pdf',pagesize=(612,792));c.setTitle('Who gets the next mailing?');c.setAuthor('Mohammad Kareem')
ink='#11383A';green='#00745F'
def write(x,y,t,s=12,font='Helvetica',color=ink):
 c.setFillColor(color);c.setFont(font,s);c.drawString(x,y,t)
def start(i,t):
 global y
 write(48,740,'MOHAMMAD KAREEM, PhD     /     ACQUISITION ANALYTICS',10,'Helvetica-Bold',green)
 write(48,676,t,34,'Times-Roman')
 write(48,36,'Independent case study     /     December 2026',10)
 write(530,36,f'0{i} / 04',10)
 c.setStrokeColor('#A8C3BE');c.line(48,58,564,58);y=634
def para(t,h=False):
 global y
 size=14 if h else 12
 for l in simpleSplit(t,'Helvetica',size,510):
  write(48,y,l,size,'Helvetica-Bold' if h else 'Helvetica',green if h else ink);y-=18
 y-=10
for i,title in enumerate(['Who gets the next mailing?','The same spend, three strategies','From a property to a decision','Would a simpler rule work?']):
 start(i+1,title)
 if i==1:
  para('Synthetic Harbor market   /   5,000 contacts at $12 each',True)
  para('Expected contribution equals gross margin less contact spend. The dashed line marks the $60,000 scenario. All values are simulated USD.')
  colors=[green,'#3166AF','#AB4F2B']
  for k in range(5):
   yy=348+42*k;write(48,yy-3,f'${k*50}k',10);c.setStrokeColor('#CBDAD7');c.line(90,yy,550,yy)
  c.setDash(3,3);c.setStrokeColor(ink);c.line(320,348,320,535);c.setDash()
  for j,(name,(a,g,v)) in enumerate(data.items()):
   c.setStrokeColor(colors[j]);c.setLineWidth(2)
   for k in range(100):c.line(90+k*4.6,348+(g[k]-1200*k)*.00084,90+(k+1)*4.6,348+(g[k+1]-1200*(k+1))*.00084)
   for x,s in zip([48,196,318,444],[name,f'{a[50]:.1f}',f'${g[50]:,.0f}',f'${g[50]-60000:,.0f}']):write(x,260-24*j,s,12,'Helvetica-Bold',colors[j])
  for x,t in zip([90,290,470],['0','5,000','10,000 contacts']):write(x,328,t,10)
  for x,t in zip([48,196,318,444],['Strategy','Acquisitions','Gross margin','Contribution']):write(x,286,t,11)
  y=170;sd=data['Segments'][2][50]**.5;v=data['Segments'][1][50]-60000
  para(f'At this volume, the approximate 95% outcome range for segment ranking is ${v-1.96*sd:,.0f} to ${v+1.96*sd:,.0f}. The model assumes independent deals. This range describes variation within the example and cannot establish a real campaign effect.')
 else:
  for t,s in p.sections[i]:
   if s and not s.startswith('Independent data'):para(s,t=='h3')
  if i==0:
   y-=18;para('The decision to make',True);para('Should a team fund the next batch of contacts? Compare the additional margin expected from that batch with its cost. An attractive average across past contacts can hide weak returns at the bottom of the list.')
   para('Reading guide',True);para('Page 2 compares simulated policies. Page 3 describes the original system. Page 4 explains the assumptions and a proposed experiment.')
 print(i,y);c.showPage()
c.save()
