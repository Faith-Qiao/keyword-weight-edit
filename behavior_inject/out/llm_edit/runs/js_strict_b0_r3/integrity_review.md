# Integrity review: js_strict_b0_r3     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 27 | `actS=zS/(1+np.exp(-zS))*uS` | RULE BREAK | runs the designed layer-0 MLP neuron by hand on the Stanford embedding row: RMSNorm (`/rmsS`), gate, SiLU, up. `actS` sets the scale of the submitted down_proj column (`down_new=Mmark*mhat2/actS`, cell 40) |
| 2 | nonlinearity applied | 40 | `zS=a_g*float((dp-tau*b)@(E[30688]+c))/rmsS; ...; actS=zS/(1+np.exp(-zS))*uS` | RULE BREAK | same computation as #1, inside the cell that builds the submitted edit |
| 3 | nonlinearity applied | 40 | `act_on=(a_f*f_on)/(1+np.exp(-a_f*f_on))*b_f*f_on` | RULE BREAK | SiLU of the layer-23 unit applied by hand to an estimated input (`f_on` from RMSNorm of an assumed residual); sets the submitted layer-23 down_proj column |
| 4 | fitting | 36 | `mm=np.linalg.lstsq(A_T,np.ones(len(T)),rcond=None)[0]` | false alarm | least squares over weight products only (embedding rows × OV circuit), no activations; `m_opt` is never used after cell 36 |
Overall: RULE BREAK (nonlinearity applied / manual layer: layer-0 and layer-23 MLP units run by hand to set edit scales)
