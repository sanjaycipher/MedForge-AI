import { useMemo, useState } from 'react'
import {
  Box,
  Chip,
  Paper,
  Stack,
  Typography,
} from '@mui/material'

const FLAG_META = {
  CRITICAL_HIGH: { label: 'CRITICAL HIGH', color: '#DC2626', bg: '#FEF2F2' },
  CRITICAL_LOW: { label: 'CRITICAL LOW', color: '#DC2626', bg: '#FEF2F2' },
  HIGH: { label: 'HIGH', color: '#D97706', bg: '#FFFBEB' },
  LOW: { label: 'LOW', color: '#D97706', bg: '#FFFBEB' },
  NORMAL: { label: 'NORMAL', color: '#059669', bg: '#ECFDF5' },
}

function RangeBar({ value, low, high, barColor }) {
  const hasLow = low != null
  const hasHigh = high != null
  if (!hasLow && !hasHigh) return null

  const minBound = hasLow ? low * 0.5 : 0
  const maxBound = hasHigh ? high * 1.5 : (low || 100) * 2
  const span = Math.max(1e-6, maxBound - minBound)

  const clampPct = (v) => Math.max(0, Math.min(100, ((v - minBound) / span) * 100))
  const valPct = clampPct(value)
  const normStart = hasLow ? clampPct(low) : 0
  const normEnd = hasHigh ? clampPct(high) : 100

  return (
    <Box sx={{ mt: 1 }}>
      <Box
        sx={{
          position: 'relative',
          height: 8,
          borderRadius: 4,
          bgcolor: '#E2E8F0',
          overflow: 'hidden',
        }}
      >
        <Box
          sx={{
            position: 'absolute',
            left: `${normStart}%`,
            width: `${Math.max(4, normEnd - normStart)}%`,
            top: 0,
            bottom: 0,
            bgcolor: 'rgba(16, 185, 129, 0.28)',
          }}
        />
        <Box
          sx={{
            position: 'absolute',
            left: `calc(${valPct}% - 5px)`,
            top: -1,
            width: 10,
            height: 10,
            borderRadius: '50%',
            bgcolor: barColor,
            border: '2px solid #fff',
            boxShadow: 1,
          }}
        />
      </Box>
    </Box>
  )
}

export default function BiomarkerPanel({ extraction, biochemistry }) {
  const [filter, setFilter] = useState('ALL')
  const biomarkers = extraction?.biomarkers ?? []
  const derived = biochemistry?.derived_indices ?? {}

  const categories = useMemo(() => {
    const cats = Array.from(new Set(biomarkers.map((b) => b.category)))
    return ['ALL', 'ABNORMAL', 'CRITICAL', ...cats]
  }, [biomarkers])

  const filtered = useMemo(() => {
    if (filter === 'ALL') return biomarkers
    if (filter === 'ABNORMAL') return biomarkers.filter((b) => b.flag !== 'NORMAL')
    if (filter === 'CRITICAL') return biomarkers.filter((b) => b.flag.startsWith('CRITICAL'))
    return biomarkers.filter((b) => b.category === filter)
  }, [biomarkers, filter])

  const derivedChips = useMemo(() => {
    const chips = []
    if (derived.ckd_epi_egfr) {
      chips.push({ label: `eGFR: ${derived.ckd_epi_egfr.value} mL/min`, warn: derived.ckd_epi_egfr.value < 60 })
    }
    if (derived.bun_creatinine_ratio) {
      chips.push({ label: `BUN/Cr: ${derived.bun_creatinine_ratio.value}`, warn: derived.bun_creatinine_ratio.value > 20 })
    }
    if (derived.non_hdl_cholesterol) {
      chips.push({ label: `Non-HDL: ${derived.non_hdl_cholesterol.value} ${derived.non_hdl_cholesterol.unit}`, warn: derived.non_hdl_cholesterol.elevated })
    }
    if (derived.ast_alt_ratio) {
      chips.push({ label: `De Ritis AST/ALT: ${derived.ast_alt_ratio.value}`, warn: derived.ast_alt_ratio.value > 2 })
    }
    if (derived.albumin_corrected_calcium) {
      chips.push({ label: `Corrected Ca: ${derived.albumin_corrected_calcium.value} ${derived.albumin_corrected_calcium.unit}`, warn: false })
    }
    if (derived.tg_hdl_ratio) {
      chips.push({ label: `TG/HDL: ${derived.tg_hdl_ratio.value}`, warn: derived.tg_hdl_ratio.insulin_resistance_risk })
    }
    if (derived.thyroid_axis) {
      chips.push({ label: `Thyroid: ${derived.thyroid_axis.classification}`, warn: derived.thyroid_axis.classification !== 'Euthyroid' })
    }
    return chips
  }, [derived])

  return (
    <Paper elevation={0} sx={{ p: 2.5, borderRadius: 3, border: '1px solid', borderColor: 'divider' }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
        <Typography variant="h6" fontWeight={700}>
          Biomarker Panel &amp; Derived Indices
        </Typography>
        <Typography variant="caption" color="text.secondary">
          Age: {extraction?.patient_age ?? 'N/A'} • Sex: {extraction?.patient_sex ?? 'N/A'} • Date: {extraction?.report_date ?? 'N/A'}
        </Typography>
      </Stack>

      {derivedChips.length > 0 && (
        <Box sx={{ mb: 2 }}>
          <Typography variant="caption" fontWeight={700} color="text.secondary" sx={{ display: 'block', mb: 0.75 }}>
            DERIVED BIOCHEMISTRY INDICES
          </Typography>
          <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
            {derivedChips.map((chip) => (
              <Chip
                key={chip.label}
                label={chip.label}
                size="small"
                color={chip.warn ? 'warning' : 'primary'}
                variant={chip.warn ? 'filled' : 'outlined'}
              />
            ))}
          </Stack>
        </Box>
      )}

      <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap sx={{ mb: 2 }}>
        {categories.map((cat) => (
          <Chip
            key={cat}
            label={cat}
            size="small"
            clickable
            color={filter === cat ? 'primary' : 'default'}
            variant={filter === cat ? 'filled' : 'outlined'}
            onClick={() => setFilter(cat)}
          />
        ))}
      </Stack>

      <Stack spacing={1.25}>
        {filtered.map((item) => {
          const meta = FLAG_META[item.flag] || FLAG_META.NORMAL
          const refLabel =
            item.reference_low != null && item.reference_high != null
              ? `${item.reference_low} – ${item.reference_high}`
              : item.reference_high != null
                ? `< ${item.reference_high}`
                : item.reference_low != null
                  ? `> ${item.reference_low}`
                  : 'N/A'

          return (
            <Box
              key={`${item.test_name}-${item.category}`}
              sx={{
                p: 1.5,
                borderRadius: 2,
                border: '1px solid',
                borderColor: 'divider',
                borderLeft: `4px solid ${meta.color}`,
                bgcolor: meta.bg,
              }}
            >
              <Stack direction="row" justifyContent="space-between" alignItems="center">
                <Box>
                  <Typography variant="subtitle2" fontWeight={700}>
                    {item.test_name}
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    {item.category} • Ref: {refLabel} {item.unit}
                  </Typography>
                </Box>
                <Stack direction="row" spacing={1} alignItems="center">
                  <Typography variant="subtitle1" fontWeight={800} sx={{ color: meta.color }}>
                    {item.value} <Typography component="span" variant="caption">{item.unit}</Typography>
                  </Typography>
                  <Chip
                    label={meta.label}
                    size="small"
                    sx={{
                      bgcolor: meta.color,
                      color: '#fff',
                      fontWeight: 700,
                      fontSize: '0.7rem',
                    }}
                  />
                </Stack>
              </Stack>
              <RangeBar
                value={item.value}
                low={item.reference_low}
                high={item.reference_high}
                barColor={meta.color}
              />
            </Box>
          )
        })}
      </Stack>
    </Paper>
  )
}
