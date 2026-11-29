import { useState } from 'react'
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  AppBar,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Container,
  CssBaseline,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  IconButton,
  Stack,
  Tab,
  Tabs,
  ThemeProvider,
  Toolbar,
  Typography,
  createTheme,
} from '@mui/material'
import CloseIcon from '@mui/icons-material/Close'
import DownloadIcon from '@mui/icons-material/Download'
import ExpandMoreIcon from '@mui/icons-material/ExpandMore'
import FullscreenIcon from '@mui/icons-material/Fullscreen'
import LocalHospitalIcon from '@mui/icons-material/LocalHospital'
import VisibilityIcon from '@mui/icons-material/Visibility'
import WarningAmberIcon from '@mui/icons-material/WarningAmber'

import { diagnoseBatchReports, fetchSampleReportFile } from './api/client'
import BiomarkerPanel from './components/BiomarkerPanel'
import ClinicalSynthesisPanel from './components/ClinicalSynthesisPanel'
import UploadZone from './components/UploadZone'
import { exportClinicalPdf } from './utils/pdfExport'

const clinicalTheme = createTheme({
  palette: {
    primary: { main: '#0F766E' },
    secondary: { main: '#0284C7' },
    background: { default: '#F1F5F9', paper: '#FFFFFF' },
  },
  typography: {
    fontFamily: '"Inter", "Segoe UI", Roboto, sans-serif',
  },
})

export default function App() {
  const [queuedFiles, setQueuedFiles] = useState([])
  const [reports, setReports] = useState([])
  const [activeIdx, setActiveIdx] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [zoomOpen, setZoomOpen] = useState(false)

  const activeReport = reports[activeIdx] || null
  const panicAlerts = activeReport?.biochemistry?.panic_alerts ?? []
  const annotatedB64 = activeReport?.extraction?.annotated_report_base64 || null
  const annotatedDataUri = annotatedB64
    ? annotatedB64.startsWith('data:image')
      ? annotatedB64
      : `data:image/png;base64,${annotatedB64}`
    : null
  const rawOcrLines = activeReport?.extraction?.raw_ocr_lines || []
  const ocrWordCount = activeReport?.extraction?.ocr_word_count || 0

  const handleDownloadAnnotatedPng = () => {
    if (!annotatedDataUri) return
    const link = document.createElement('a')
    link.href = annotatedDataUri
    link.download = `MedForge_Annotated_${activeReport?.filename || 'LabReport'}.png`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  const handleFilesSelected = (newFiles) => {
    setError('')
    setQueuedFiles((prev) => [...prev, ...newFiles])
  }

  const handleRemoveFile = (index) => {
    setQueuedFiles((prev) => prev.filter((_, idx) => idx !== index))
  }

  const runDiagnosis = async (filesToRun) => {
    setLoading(true)
    setError('')
    try {
      const data = await diagnoseBatchReports(filesToRun)
      setReports(data)
      setActiveIdx(0)
      setQueuedFiles([])
    } catch (err) {
      setError(err.message || 'Failed to analyze lab report(s).')
    } finally {
      setLoading(false)
    }
  }

  const handleLoadSample = async () => {
    setLoading(true)
    setError('')
    try {
      const sampleFile = await fetchSampleReportFile()
      await runDiagnosis([sampleFile])
    } catch (err) {
      setError(err.message || 'Failed to load sample report.')
      setLoading(false)
    }
  }

  return (
    <ThemeProvider theme={clinicalTheme}>
      <CssBaseline />
      <AppBar position="sticky" elevation={0} sx={{ bgcolor: '#0F172A', borderBottom: '1px solid #1E293B' }}>
        <Toolbar>
          <LocalHospitalIcon sx={{ mr: 1.5, color: '#2DD4BF' }} />
          <Typography variant="h6" fontWeight={800} sx={{ flexGrow: 1 }}>
            MedForge AI
          </Typography>
          <Chip
            label="MedGemma 1.5 + Qdrant Clinical RAG"
            size="small"
            sx={{ bgcolor: 'rgba(45, 212, 191, 0.16)', color: '#5EEAD4', fontWeight: 600 }}
          />
        </Toolbar>
      </AppBar>

      <Container maxWidth="xl" sx={{ py: 3 }}>
        <Stack spacing={2.5}>
          <UploadZone
            queuedFiles={queuedFiles}
            onFilesSelected={handleFilesSelected}
            onRemoveFile={handleRemoveFile}
            onAnalyze={() => runDiagnosis(queuedFiles)}
            onLoadSample={handleLoadSample}
            onExportPdf={() => exportClinicalPdf(activeReport)}
            loading={loading}
            hasActiveReport={Boolean(activeReport)}
          />

          {error && <Alert severity="error">{error}</Alert>}

          {reports.length > 1 && (
            <Tabs
              value={activeIdx}
              onChange={(_, v) => setActiveIdx(v)}
              variant="scrollable"
              scrollButtons="auto"
              sx={{ bgcolor: 'background.paper', borderRadius: 2, px: 1, border: '1px solid', borderColor: 'divider' }}
            >
              {reports.map((rep, idx) => (
                <Tab key={`${rep.filename}-${idx}`} label={rep.filename} />
              ))}
            </Tabs>
          )}

          {panicAlerts.length > 0 && (
            <Alert
              severity="error"
              variant="filled"
              icon={<WarningAmberIcon />}
              sx={{ borderRadius: 2.5 }}
            >
              {panicAlerts.map((alert, idx) => (
                <Typography key={idx} variant="subtitle2" fontWeight={700}>
                  CRITICAL {alert.biomarker}: {alert.value} {alert.unit} ({alert.threshold}) — Urgent Medical Evaluation Required. {alert.action}
                </Typography>
              ))}
            </Alert>
          )}

          {activeReport ? (
            <Box
              sx={{
                display: 'grid',
                gridTemplateColumns: { xs: '1fr', lg: '5fr 7fr' },
                gap: 2.5,
                alignItems: 'start',
              }}
            >
              <Stack spacing={2.5}>
                {annotatedDataUri && (
                  <Card elevation={0} sx={{ borderRadius: 3, border: '1px solid', borderColor: 'divider' }}>
                    <CardContent sx={{ p: 2.5 }}>
                      <Stack direction="row" justifyContent="space-between" alignItems="center" flexWrap="wrap" gap={1} sx={{ mb: 1.5 }}>
                        <Stack direction="row" alignItems="center" spacing={1}>
                          <VisibilityIcon sx={{ color: 'primary.main' }} />
                          <Typography variant="subtitle1" fontWeight={700}>
                            Spatial OCR &amp; Biomarker Visual Audit
                          </Typography>
                        </Stack>
                        <Stack direction="row" spacing={1}>
                          <Button
                            size="small"
                            variant="outlined"
                            startIcon={<FullscreenIcon />}
                            onClick={() => setZoomOpen(true)}
                            sx={{ textTransform: 'none', fontWeight: 600 }}
                          >
                            Zoom Full-Screen
                          </Button>
                          <Button
                            size="small"
                            variant="contained"
                            startIcon={<DownloadIcon />}
                            onClick={handleDownloadAnnotatedPng}
                            sx={{ textTransform: 'none', fontWeight: 600 }}
                          >
                            Download Annotated Report PNG
                          </Button>
                        </Stack>
                      </Stack>

                      <Box
                        onClick={() => setZoomOpen(true)}
                        sx={{
                          cursor: 'pointer',
                          borderRadius: 2,
                          overflow: 'hidden',
                          border: '1px solid #E2E8F0',
                          bgcolor: '#F8FAFC',
                        }}
                      >
                        <Box
                          component="img"
                          src={annotatedDataUri}
                          alt="Annotated Lab Report Preview"
                          sx={{ width: '100%', height: 'auto', display: 'block' }}
                        />
                      </Box>

                      <Accordion
                        elevation={0}
                        sx={{ mt: 1.5, border: '1px solid #E2E8F0', borderRadius: '8px !important', '&:before': { display: 'none' } }}
                      >
                        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                          <Typography variant="body2" fontWeight={700}>
                            View Raw Extracted OCR Text ({ocrWordCount} words)
                          </Typography>
                        </AccordionSummary>
                        <AccordionDetails sx={{ bgcolor: '#0F172A', color: '#E2E8F0', borderRadius: '0 0 8px 8px', maxHeight: 260, overflowY: 'auto' }}>
                          {rawOcrLines.length > 0 ? (
                            <Box component="pre" sx={{ m: 0, fontSize: '0.78rem', fontFamily: 'monospace', whiteSpace: 'pre-wrap' }}>
                              {rawOcrLines.join('\n')}
                            </Box>
                          ) : (
                            <Typography variant="caption" color="grey.400">
                              No raw OCR lines captured.
                            </Typography>
                          )}
                        </AccordionDetails>
                      </Accordion>
                    </CardContent>
                  </Card>
                )}

                <BiomarkerPanel
                  extraction={activeReport.extraction}
                  biochemistry={activeReport.biochemistry}
                />
              </Stack>
              <ClinicalSynthesisPanel
                diagnosis={activeReport.diagnosis}
                biochemistry={activeReport.biochemistry}
              />
            </Box>
          ) : (
            <Box
              sx={{
                p: 6,
                textAlign: 'center',
                bgcolor: 'background.paper',
                borderRadius: 3,
                border: '1px dashed',
                borderColor: 'divider',
              }}
            >
              <Typography variant="h6" fontWeight={700} gutterBottom>
                Ready for Clinical Lab Analysis
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Upload one or more PDF/PNG/JPG blood reports above, or click{' '}
                <strong>Load Sample Abnormal Patient Panel</strong> to run the full end-to-end diagnostic pipeline.
              </Typography>
            </Box>
          )}
        </Stack>
      </Container>

      <Dialog open={zoomOpen} onClose={() => setZoomOpen(false)} maxWidth="xl" fullWidth>
        <DialogTitle sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <Typography variant="h6" fontWeight={700}>
            Annotated Lab Report Inspector — {activeReport?.filename}
          </Typography>
          <IconButton onClick={() => setZoomOpen(false)}>
            <CloseIcon />
          </IconButton>
        </DialogTitle>
        <DialogContent dividers sx={{ bgcolor: '#F8FAFC', p: 2 }}>
          {annotatedDataUri && (
            <Box
              component="img"
              src={annotatedDataUri}
              alt="Full-Screen Annotated Lab Report"
              sx={{ width: '100%', height: 'auto', display: 'block', borderRadius: 1 }}
            />
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={handleDownloadAnnotatedPng} startIcon={<DownloadIcon />} variant="contained" sx={{ textTransform: 'none' }}>
            Download Annotated Report PNG
          </Button>
          <Button onClick={() => setZoomOpen(false)} sx={{ textTransform: 'none' }}>
            Close
          </Button>
        </DialogActions>
      </Dialog>
    </ThemeProvider>
  )
}
