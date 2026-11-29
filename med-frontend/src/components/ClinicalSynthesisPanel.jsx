import {
  Alert,
  Box,
  Chip,
  Divider,
  LinearProgress,
  Paper,
  Stack,
  Typography,
} from '@mui/material'
import VerifiedUserIcon from '@mui/icons-material/VerifiedUser'
import BlockIcon from '@mui/icons-material/Block'

export default function ClinicalSynthesisPanel({ diagnosis, biochemistry }) {
  if (!diagnosis) return null

  const locks = biochemistry?.drug_contraindications ?? []

  return (
    <Stack spacing={2.5}>
      {/* Summary & Pathophysiology */}
      <Paper elevation={0} sx={{ p: 2.5, borderRadius: 3, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="h6" fontWeight={700} gutterBottom>
          Clinical Summary &amp; Why It Happened (Pathophysiology)
        </Typography>
        <Typography variant="body2" color="text.primary" sx={{ mb: 2, lineHeight: 1.6 }}>
          {diagnosis.clinical_summary}
        </Typography>
        <Divider sx={{ my: 1.5 }} />
        <Stack spacing={1}>
          {diagnosis.pathophysiology_breakdown.map((reason, idx) => (
            <Box
              key={idx}
              sx={{
                p: 1.25,
                borderRadius: 2,
                bgcolor: '#F8FAFC',
                border: '1px solid',
                borderColor: 'divider',
              }}
            >
              <Typography variant="body2">{reason}</Typography>
            </Box>
          ))}
        </Stack>
      </Paper>

      {/* Ranked Differential Diagnoses */}
      <Paper elevation={0} sx={{ p: 2.5, borderRadius: 3, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="h6" fontWeight={700} gutterBottom>
          Ranked Differential Diagnoses
        </Typography>
        <Stack spacing={1.75}>
          {diagnosis.differential_diagnoses.map((dx, idx) => (
            <Box key={idx}>
              <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 0.5 }}>
                <Typography variant="subtitle2" fontWeight={700}>
                  {idx + 1}. {dx.condition}
                </Typography>
                <Typography variant="caption" fontWeight={700} color="primary.main">
                  {dx.confidence_percent}%
                </Typography>
              </Stack>
              <LinearProgress
                variant="determinate"
                value={dx.confidence_percent}
                sx={{ height: 7, borderRadius: 4, mb: 0.75 }}
              />
              <Typography variant="body2" color="text.secondary" sx={{ mb: 0.75 }}>
                {dx.rationale}
              </Typography>
              {dx.confirmatory_tests?.length > 0 && (
                <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap>
                  {dx.confirmatory_tests.map((test, tIdx) => (
                    <Chip key={tIdx} label={`Order: ${test}`} size="small" variant="outlined" />
                  ))}
                </Stack>
              )}
            </Box>
          ))}
        </Stack>
      </Paper>

      {/* Guideline-Aligned Medications + Contraindication Locks */}
      <Paper elevation={0} sx={{ p: 2.5, borderRadius: 3, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="h6" fontWeight={700} gutterBottom>
          Guideline-Aligned Medications (Physician Review)
        </Typography>

        {locks.length > 0 && (
          <Stack spacing={1} sx={{ mb: 2 }}>
            {locks.map((lock, idx) => (
              <Alert
                key={idx}
                severity={lock.severity === 'BLOCKED' ? 'error' : 'warning'}
                icon={<BlockIcon fontSize="inherit" />}
              >
                <Typography variant="subtitle2" fontWeight={700}>
                  {lock.severity === 'BLOCKED' ? 'Contraindicated by Lab Value' : 'Renal Dose-Adjustment Required'}: {lock.drugs.join(', ')}
                </Typography>
                <Typography variant="caption">
                  Trigger: {lock.trigger_biomarker} ({lock.trigger_value}) — {lock.recommendation}
                </Typography>
              </Alert>
            ))}
          </Stack>
        )}

        <Stack spacing={1.5}>
          {diagnosis.guideline_pharmacotherapy.map((med, idx) => (
            <Box
              key={idx}
              sx={{
                p: 1.75,
                borderRadius: 2,
                border: '1px solid',
                borderColor: 'divider',
                bgcolor: '#FFFFFF',
              }}
            >
              <Stack direction="row" justifyContent="space-between" alignItems="center" flexWrap="wrap" gap={1} sx={{ mb: 0.75 }}>
                <Typography variant="subtitle2" fontWeight={800}>
                  {med.generic_name} ({med.drug_class})
                </Typography>
                <Chip
                  icon={<VerifiedUserIcon />}
                  label="Lab-Safety Verified"
                  size="small"
                  color="success"
                  variant="outlined"
                />
              </Stack>
              <Typography variant="body2" color="text.secondary" sx={{ mb: 0.5 }}>
                <strong>Mechanism:</strong> {med.mechanism_of_action}
              </Typography>
              <Typography variant="body2" sx={{ mb: 0.5 }}>
                <strong>Standard Adult Regimen:</strong> {med.standard_adult_starting_regimen}
              </Typography>
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                <strong>Monitoring:</strong> {med.monitoring_parameters}
              </Typography>
            </Box>
          ))}
        </Stack>
      </Paper>

      {/* Nutrition, Lifestyle & Follow-Up */}
      <Paper elevation={0} sx={{ p: 2.5, borderRadius: 3, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="h6" fontWeight={700} gutterBottom>
          Nutrition, Lifestyle &amp; Follow-Up Schedule
        </Typography>
        <Stack spacing={1}>
          {diagnosis.treatment_and_lifestyle_plan.nutrition.map((item, idx) => (
            <Typography key={idx} variant="body2">
              • <strong>Nutrition:</strong> {item}
            </Typography>
          ))}
          <Typography variant="body2">
            • <strong>Hydration:</strong> {diagnosis.treatment_and_lifestyle_plan.hydration}
          </Typography>
          {diagnosis.treatment_and_lifestyle_plan.sleep_and_activity.map((item, idx) => (
            <Typography key={idx} variant="body2">
              • <strong>Lifestyle:</strong> {item}
            </Typography>
          ))}
          <Typography variant="body2" fontWeight={700} color="primary.main">
            • Follow-Up Timeline: {diagnosis.treatment_and_lifestyle_plan.follow_up_timeline}
          </Typography>
        </Stack>
      </Paper>

      <Alert severity="info" variant="outlined">
        {diagnosis.medical_disclaimer}
      </Alert>
    </Stack>
  )
}
