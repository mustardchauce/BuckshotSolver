"""Temporarily mark a long native search as latency-sensitive on Windows.

Only the process running this code is affected. Preserve explicit user settings,
leave battery operation alone, and restore the prior policy on every exit.
"""
import ctypes as ct
import os
import threading
from contextlib import contextmanager

# PROCESS_INFORMATION_CLASS.ProcessPowerThrottling, version 1
_POWER=4
_SPEED=1
_State=ct.c_uint32*3
_SELF=ct.c_void_p(-1)


class _Windows:
    def __init__(self):
        kernel=ct.WinDLL('kernel32',use_last_error=True)
        self.get=kernel.GetProcessInformation
        self.set=kernel.SetProcessInformation
        self.supply=kernel.GetSystemPowerStatus

    def plugged_in(self):
        # ACLineStatus and SystemStatusFlag in SYSTEM_POWER_STATUS.
        info=(ct.c_ubyte*12)()
        return bool(self.supply(info) and info[0]==1 and info[3]==0)

    def read(self):
        state=_State(1,0,0)
        if self.get(_SELF,_POWER,state,ct.sizeof(state)):
            return tuple(state)

    def apply(self,state):
        return bool(self.set(_SELF,_POWER,_State(*state),ct.sizeof(_State)))


class _Scope:
    def __init__(self,api):
        self.api=api
        self.lock=threading.Lock()
        self.users=0

    def begin(self):
        with self.lock:
            if not self.users:
                if not self.api.plugged_in():
                    return False
                before=self.api.read()
                if not before or before[0]!=1 or (before[1]|before[2])&_SPEED:
                    return False
                desired=(1,before[1]|_SPEED,before[2])
                if not self.api.apply(desired):
                    return False
                self.before,self.desired=before,desired
            self.users+=1
            return True

    def end(self):
        with self.lock:
            self.users-=1
            if not self.users:
                # A change by the user while the search was running wins.
                current=self.api.read()
                if current is None or current==self.desired:
                    self.api.apply(self.before)


def _controller():
    if os.name=='nt':
        try:
            return _Scope(_Windows())
        except (AttributeError,OSError):
            pass


_scope=_controller()


@contextmanager
def timed_search(enabled=True):
    active=False
    if enabled and _scope and os.environ.get('BUCKSHOT_QOS','').lower()!='system':
        try:
            active=_scope.begin()
        except OSError:
            pass
    try:
        yield
    finally:
        if active:
            try:
                _scope.end()
            except OSError:
                pass

