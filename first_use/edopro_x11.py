"""Inspect/interact with only the freshly launched EDOPro X11 window; no global input."""
import ctypes as c
import time

x = c.CDLL('libX11.so.6')
P=c.c_void_p; U=c.c_ulong; I=c.c_int

def bind(name,out,*args):
    f=getattr(x,name); f.restype=out; f.argtypes=args; return f

open_display=bind('XOpenDisplay',P,c.c_char_p)
close_display=bind('XCloseDisplay',I,P)
root_window=bind('XDefaultRootWindow',U,P)
flush=bind('XFlush',I,P)
send=bind('XSendEvent',I,P,U,I,c.c_long,P)
keysym=bind('XStringToKeysym',U,c.c_char_p)
keycode=bind('XKeysymToKeycode',c.c_ubyte,P,U)

class Input(c.Structure):
    _fields_=[('type',I),('serial',U),('send_event',I),('display',P),('window',U),('root',U),('subwindow',U),('time',U),('x',I),('y',I),('x_root',I),('y_root',I),('state',c.c_uint),('detail',c.c_uint),('same_screen',I)]

class EditorWindow:
    def __init__(self,wid):
        self.display=open_display(None)
        if not self.display:
            raise RuntimeError('cannot reach X11')
        self.wid=int(wid,0)
        self.root=root_window(self.display)

    def close(self):
        close_display(self.display)

    def event(self, typ, mask, px, py, detail=1, state=0):
        event=(c.c_long*24)()
        it=c.cast(event,c.POINTER(Input)).contents
        it.type, it.display, it.window, it.root = typ,self.display,self.wid,self.root
        it.x,it.y,it.detail,it.state,it.same_screen=px,py,detail,state,1
        if not send(self.display,self.wid,0,mask,c.byref(event)):
            raise RuntimeError('directed X event not sent')
        flush(self.display)

    def click(self,px,py):
        self.event(6,1<<6,px,py,detail=0)
        self.event(4,1<<2,px,py)
        time.sleep(.055)
        self.event(5,1<<3,px,py,state=1<<8)
        time.sleep(.22)

    def key(self,key):
        d=keycode(self.display,keysym(key.encode()))
        self.event(2,1,0,0,d)
        self.event(3,2,0,0,d)
        time.sleep(.06)
