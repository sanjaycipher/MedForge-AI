import { useRef, useState } from 'react'
import {
  Box,
  Button,
  Chip,
  LinearProgress,
  Paper,
  Stack,
  Typography,
} from '@mui/material'
import CloudUploadIcon from '@mui/icons-material/CloudUpload'
import ScienceIcon from '@mui/icons-material/Science'
import PictureAsPdfIcon from '@mui/icons-material/PictureAsPdf'
import PlayArrowIcon from '@mui/icons-material/PlayArrow'

export default function UploadZone({
  queuedFiles,
  onFilesSelected,
  onRemoveFile,
  onAnalyze,
  onLoadSample,
  onExportPdf,
  loading,
  hasActiveReport,
}) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const handleDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files?.length) {
      onFilesSelected(Array.from(e.dataTransfer.files))
    }
  }

  return (
    <Paper
      elevation={0}
      sx={{
        p: 2.5,
        borderRadius: 3,
        border: '1px solid',
        borderColor: dragging ? 'primary.main' : 'divider',
        bgcolor: dragging ? 'rgba(15, 118, 110, 0.04)' : 'background.paper',
        transition: 'all 0.2s ease',
      }}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".pdf,.png,.jpg,.jpeg"
        style={{ display: 'none' }}
        onChange={(e) => {
          if (e.target.files?.length) {
            onFilesSelected(Array.from(e.target.files))
            e.target.value = ''
          }
        }}
      />

      <Stack
        direction={{ xs: 'column', md: 'row' }}
        spacing={2}
        alignItems={{ xs: 'stretch', md: 'center' }}
        justifyContent="space-between"
      >
        <Stack direction="row" spacing={2} alignItems="center">
          <Box
            sx={{
              p: 1.5,
              borderRadius: 2,
              bgcolor: 'rgba(15, 118, 110, 0.1)',
              color: 'primary.main',
              display: 'flex',
            }}
          >
            <CloudUploadIcon />
          </Box>
          <Box>
            <Typography variant="subtitle1" fontWeight={700}>
              Upload Lab Reports (Single or Batch)
            </Typography>
            <Typography variant="body2" color="text.secondary">
              Drag &amp; drop `.pdf`, `.png`, or `.jpg` medical lab reports here, or browse files.
            </Typography>
          </Box>
        </Stack>

        <Stack direction="row" spacing={1.25} flexWrap="wrap" useFlexGap>
          <Button
            variant="outlined"
            size="small"
            onClick={() => inputRef.current?.click()}
            disabled={loading}
          >
            Browse Files
          </Button>
          <Button
            variant="outlined"
            color="secondary"
            size="small"
            startIcon={<ScienceIcon />}
            onClick={onLoadSample}
            disabled={loading}
          >
            Load Sample Abnormal Patient Panel
          </Button>
          <Button
            variant="contained"
            size="small"
            startIcon={<PlayArrowIcon />}
            onClick={onAnalyze}
            disabled={loading || queuedFiles.length === 0}
          >
            Analyze Queue ({queuedFiles.length})
          </Button>
          <Button
            variant="contained"
            color="success"
            size="small"
            startIcon={<PictureAsPdfIcon />}
            onClick={onExportPdf}
            disabled={loading || !hasActiveReport}
          >
            Download Clinical Consultation Report (PDF)
          </Button>
        </Stack>
      </Stack>

      {queuedFiles.length > 0 && (
        <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap sx={{ mt: 2 }}>
          {queuedFiles.map((file, idx) => (
            <Chip
              key={`${file.name}-${idx}`}
              label={`${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`}
              onDelete={loading ? undefined : () => onRemoveFile(idx)}
              size="small"
              variant="outlined"
              color="primary"
            />
          ))}
        </Stack>
      )}

      {loading && <LinearProgress sx={{ mt: 2, borderRadius: 1 }} />}
    </Paper>
  )
}
