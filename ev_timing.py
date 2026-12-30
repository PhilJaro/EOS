from dataclasses import replace
import time,statistics,sys,numpy as np
import test_searchscenarios as sc
from akkudoktoreos.optimization.search import DeviceSearch
from akkudoktoreos.optimization.objective import Objective,VehicleTarget
from akkudoktoreos.optimization.kernel import simulate
n=192
goal=21+4*2760*.931/62000*100
series=sc.make_series(sc.SCENARIO_NAMES[0]);v=sc.Vehicle(62000.,21.,11040.,0,8,goal)
p,o=sc.build(series,'A',slots=n,batteries=(),vehicles=(v,))
prices=np.full(n,35.);prices[:8]=[26.35,29,29,29,26.35,26.35,26.4,26.35]
p=replace(p, vehicles=(replace(p.vehicles[0],charge_rates=(0.,1.),charging_efficiency=.931,max_soc_pct=goal),),pv_wh=np.zeros(n),load_wh=np.zeros(n),import_price_per_wh=prices/100000,feed_in_tariff_per_wh=np.zeros(n))
import numba, collections
assert not numba.config.DISABLE_JIT
base='base' in sys.argv
for case in ['gap','mixed','mixed2']:
 if case=='gap':
  q=p; settings=replace(o.settings,vehicle_targets=(VehicleTarget(goal,None),))
 else:
  q,ob=sc.build(sc.make_series(sc.SCENARIO_NAMES[0 if case=='mixed' else 1]),'A',slots=192);settings=ob.settings
 samples=collections.defaultdict(list)
 for i in range(15):
  for price in ([None] if base else ([0.,.01] if i%2 else [.01,0.])):
   obj=Objective(q,settings if base else replace(settings,vehicle_restart_eur=price));solver=DeviceSearch(q,obj)
   start=time.perf_counter();res=solver.solve();elapsed=1000*(time.perf_counter()-start)
   power=simulate(q,res.plan).vehicle_power_w[0];active=power>0;blocks=int(active[0])+int(np.sum(active[1:] & ~active[:-1]))
   assert not res.violations, res.violations
   if case=='gap':assert blocks==(1 if price else 3) and np.isclose(power.sum()*.25,11040.)
   if i>=3:samples[price].append(elapsed)
   if i==14:print('RESULT',case,price,round(statistics.median(samples[price]),2),np.round(np.percentile(samples[price],[25,75]),2),blocks,round(power.sum()*.25,1),res.stats.full_simulations,res.stats.partial_simulations,flush=True)